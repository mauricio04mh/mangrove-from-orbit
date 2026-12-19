"""Labels.

Selects, in each of the two study regions (Ciénaga de Zapata and the north coast of Sancti
Spíritus and Ciego de Ávila), the 10 x 10 km blocks that hold 90 % of its mangrove (GMW 2020),
assigns them to train / val / test zones and writes, for each block:
  data/processed/labels/2020/<block>.tif      0 no mangrove, 1 mangrove (GMW and WorldCover
                                              agree), 2 only GMW, 3 only WorldCover
  data/processed/labels/gmw_<year>/<block>.tif  GMW v4.1 for 2018, 2020 and 2025, 0/1
plus data/processed/blocks.csv and reports/tables/labels_by_zone.csv, labels_summary.csv.

Run from the repository root with the project environment active:
    python scripts/labels.py
Existing files are neither downloaded nor written again, so it can be re-run after an
interruption. Downloads (free, no account): a few MB of GMW 2020 from Zenodo, ~0.1 GB of
ESA WorldCover from AWS and ~0.5 GB of GMW v4.1 vectors from Zenodo.
"""
import csv
import math

import fiona
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from mangrove import paths
from mangrove.download import fetch, fetch_gunzip, fetch_zip_members
from mangrove.grid import BLOCK, blocks_for, read_on_block, tiles_in

CUBA_BBOX = (-85.0, 19.75, -74.0, 23.4)  # the block grid is built for all of Cuba, so ids never change
SHARE = 0.90  # fraction of each region's mangrove kept
PIXEL_HA = 0.01  # one 10 m pixel

GMW2020_ZIP = "https://zenodo.org/records/12756047/files/gmw_mng_2020_v4019_gtiff.zip"
GMW41_URL = "https://zenodo.org/records/21346457/files/gmw_v4112_{year}_mng_ext_cntry_info_vec.gpkg.gz?download=1"
GMW41_YEARS = (2018, 2020, 2025)
WORLDCOVER_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/{name}"
WORLDCOVER_MANGROVE = 95

# Study regions: (lon_min, lat_min, lon_max, lat_max)
REGIONS = {
    "Ciénaga de Zapata": (-82.25, 21.95, -80.85, 22.75),
    "Norte de Sancti Spíritus y Ciego de Ávila": (-79.27, 22.10, -78.38, 22.66),
}
# Zones within the regions. A block goes to the smallest box that holds its centre, so the last
# zone of each region, whose box is the whole region, takes the blocks the others leave.
ZONES = {
    "Zapata: costa sur y bahía de Cochinos": (-82.25, 21.95, -80.85, 22.25),
    "Zapata: oeste de la península": (-82.25, 22.25, -81.88, 22.55),
    "Zapata: ensenada de la Broa y centro de la Ciénaga": REGIONS["Ciénaga de Zapata"],
    "Norte: cayos de Santa María y Caguanes": (-79.27, 22.10, -78.95, 22.66),
    "Norte: Jardines del Rey": (-78.95, 22.40, -78.38, 22.66),
    "Norte: Gran Humedal del Norte de Ciego de Ávila": REGIONS["Norte de Sancti Spíritus y Ciego de Ávila"],
}
TEST = {"Zapata: costa sur y bahía de Cochinos", "Norte: Jardines del Rey"}
VAL = {"Zapata: oeste de la península"}


def region_of(lon, lat):
    """Study region whose box holds the point, or None."""
    return next((r for r, (w, s, e, n) in REGIONS.items() if w <= lon <= e and s <= lat <= n), None)


def cells(bounds, step):
    """Lower-left corners (lon, lat) of the step-degree cells that a lon/lat box touches."""
    w, s, e, n = bounds
    return {(x, y) for x in range(math.floor(w / step) * step, math.floor(e / step) * step + 1, step)
            for y in range(math.floor(s / step) * step, math.floor(n / step) * step + 1, step)}


def gmw_name(lon, lat):  # GMW tiles are named after their upper-left corner
    return f"GMW_N{lat + 1:02d}W{-lon:03d}_v4019_mng.tif"


def worldcover_name(lon, lat):  # WorldCover tiles are named after their lower-left corner
    return f"ESA_WorldCover_10m_2020_v100_N{lat:02d}W{-lon:03d}_Map.tif"


def mask_on_block(tile_paths, block, value):
    """Pixels of the block equal to value in any of the given tiles."""
    out = np.zeros((BLOCK, BLOCK), bool)
    for path in tile_paths:
        out |= read_on_block(path, block, Resampling.nearest) == value
    return out


def write(path, array, block):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=1, dtype="uint8",
                       crs=block.crs, transform=block.transform(), compress="deflate", tiled=True,
                       blockxsize=256, blockysize=256) as dst:
        dst.write(array, 1)


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def zone_of(lon, lat):
    """Zone whose box contains the point (the smallest if several), otherwise the nearest one."""
    def key(name):
        w, s, e, n = ZONES[name]
        dx = max(w - lon, 0, lon - e) * math.cos(math.radians(lat))
        return math.hypot(dx, max(s - lat, 0, lat - n)), (e - w) * (n - s)
    return min(ZONES, key=key)


def km_apart(a, b):
    """Largest of the east-west and north-south distances between two lon/lat points."""
    return max(abs(a[0] - b[0]) * 111.32 * math.cos(math.radians(a[1])), abs(a[1] - b[1]) * 110.57)


def splits_for(centers, zones):
    """Region of each block; val and test blocks that touch a train block become "buffer"."""
    splits = ["test" if z in TEST else "val" if z in VAL else "train" for z in zones]
    train = [c for c, s in zip(centers, splits) if s == "train"]
    return ["buffer" if s != "train" and any(km_apart(c, t) <= 10.5 for t in train) else s
            for c, s in zip(centers, splits)]


def rasterize_on_block(layer, block):
    """Polygons of an open vector layer burnt (value 1) onto a block."""
    shapes = [(transform_geom(layer.crs_wkt, block.crs, f.geometry.__geo_interface__), 1)
              for f in layer.filter(bbox=block.lonlat_bounds())]
    if not shapes:
        return np.zeros((BLOCK, BLOCK), "uint8")
    return rasterize(shapes, out_shape=(BLOCK, BLOCK), transform=block.transform(), fill=0, dtype="uint8")


def main():
    print("1/6 GMW 2020 (Zenodo)")
    names = sorted({gmw_name(*c) for box in REGIONS.values() for c in cells(box, 1)})
    gmw = {p.name: p for p in fetch_zip_members(GMW2020_ZIP, names, paths.RAW / "gmw")}

    def gmw_tiles(block):
        return [gmw[n] for n in (gmw_name(*c) for c in cells(block.lonlat_bounds(), 1)) if n in gmw]

    print("2/6 Mangrove per candidate block (GMW 2020)")
    blocks = [b for b in blocks_for(tiles_in(CUBA_BBOX)) if region_of(*b.center_lonlat())]
    regions = [region_of(*b.center_lonlat()) for b in blocks]
    ha = np.array([mask_on_block(gmw_tiles(b), b, 1).sum() * PIXEL_HA for b in blocks])
    selected = []
    for r in REGIONS:
        order = sorted((i for i, x in enumerate(regions) if x == r), key=lambda i: -ha[i])
        n = int(np.searchsorted(np.cumsum(ha[order]), SHARE * ha[order].sum())) + 1
        selected += [blocks[i] for i in order[:n]]
    selected.sort(key=lambda b: b.center_lonlat()[0])
    block_ha = dict(zip((b.id for b in blocks), ha))

    print("3/6 Zones and regions")
    centers = [b.center_lonlat() for b in selected]
    zones = [zone_of(*c) for c in centers]
    splits = splits_for(centers, zones)
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    with open(paths.BLOCKS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["block_id", "tile", "row", "col", "epsg", "left", "top", "lon", "lat", "region", "zone", "split",
                    "gmw_2020_ha"])
        for b, (lon, lat), z, s in zip(selected, centers, zones, splits):
            w.writerow([b.id, b.tile, b.row, b.col, b.epsg, b.left, b.top, f"{lon:.4f}", f"{lat:.4f}",
                        region_of(lon, lat), z, s, f"{block_ha[b.id]:.1f}"])

    print("4/6 Labels 2020: GMW + WorldCover (AWS)")
    wc_names = {worldcover_name(*c) for b in selected for c in cells(b.lonlat_bounds(), 3)}
    wc = {name: fetch(WORLDCOVER_URL.format(name=name), paths.RAW / "worldcover" / name) for name in sorted(wc_names)}
    for b in selected:
        path = paths.label_path("2020", b.id)
        if not path.exists():
            g = mask_on_block(gmw_tiles(b), b, 1)
            v = mask_on_block([wc[worldcover_name(*c)] for c in cells(b.lonlat_bounds(), 3)], b, WORLDCOVER_MANGROVE)
            write(path, np.select([g & v, g, v], [1, 2, 3], 0).astype("uint8"), b)

    print("5/6 GMW v4.1 2018, 2020, 2025 (Zenodo)")
    for year in GMW41_YEARS:
        url = GMW41_URL.format(year=year)
        gpkg = fetch_gunzip(url, paths.RAW / "gmw_v4112" / f"gmw_v4112_{year}_mng_ext_cntry_info_vec.gpkg")
        with fiona.open(gpkg) as layer:
            for b in selected:
                path = paths.label_path(f"gmw_{year}", b.id)
                if not path.exists():
                    write(path, rasterize_on_block(layer, b), b)

    print("6/6 Tables")
    rows = {}
    for b, (lon, lat), z, s in zip(selected, centers, zones, splits):
        codes = np.bincount(read(paths.label_path("2020", b.id)).ravel(), minlength=4)
        r = rows.setdefault(z, {"region": region_of(lon, lat), "zone": z,
                                "split": "test" if z in TEST else "val" if z in VAL else "train",
                                "blocks": 0, "buffer_blocks": 0, "agree": 0, "only_gmw": 0, "only_worldcover": 0,
                                **{f"gmw41_{y}": 0 for y in GMW41_YEARS}})
        r["blocks"] += 1
        r["buffer_blocks"] += s == "buffer"
        r["agree"] += codes[1]
        r["only_gmw"] += codes[2]
        r["only_worldcover"] += codes[3]
        for y in GMW41_YEARS:
            r[f"gmw41_{y}"] += int(read(paths.label_path(f"gmw_{y}", b.id)).sum())
    rows = [rows[z] for z in ZONES if z in rows]
    totals = []
    for name in [*REGIONS, None]:
        total = {"region": name or "", "zone": "Total", "split": ""}
        for r in rows:
            if name in (None, r["region"]):
                for k, v in r.items():
                    if k not in ("region", "zone", "split"):
                        total[k] = total.get(k, 0) + v
        totals.append(total)
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / "labels_by_zone.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["region", "zone", "split", "blocks", "buffer_blocks", "gmw_2020_ha", "worldcover_ha", "agree_ha",
                    "iou", "ignore_pct", *[f"gmw41_{y}_ha" for y in GMW41_YEARS]])
        for r in [*rows, *totals]:
            mangrove = r["agree"] + r["only_gmw"] + r["only_worldcover"]
            w.writerow([r["region"], r["zone"], r["split"], r["blocks"], r["buffer_blocks"],
                        round((r["agree"] + r["only_gmw"]) * PIXEL_HA), round((r["agree"] + r["only_worldcover"]) * PIXEL_HA),
                        round(r["agree"] * PIXEL_HA), f"{r['agree'] / max(mangrove, 1):.3f}",
                        f"{100 * (mangrove - r['agree']) / max(mangrove, 1):.1f}",
                        *[round(r[f"gmw41_{y}"] * PIXEL_HA) for y in GMW41_YEARS]])
    with open(paths.TABLES / "labels_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        selected_ha = sum(block_ha[b.id] for b in selected)
        w.writerow(["regions_gmw_2020_ha", round(ha.sum())])
        w.writerow(["mangrove_blocks", int((ha > 0).sum())])
        w.writerow(["selected_blocks", len(selected)])
        w.writerow(["selected_km2", round(len(selected) * 104.8576)])
        w.writerow(["selected_gmw_2020_ha", round(selected_ha)])
        w.writerow(["selected_share", f"{selected_ha / ha.sum():.3f}"])
        for s in ("train", "val", "test", "buffer"):
            w.writerow([f"{s}_blocks", splits.count(s)])
    print(f"Done: {len(selected)} blocks, {selected_ha / ha.sum():.1%} of {ha.sum():,.0f} ha in {len(REGIONS)} regions")


if __name__ == "__main__":
    main()
