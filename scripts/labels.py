"""Labels.

Writes, for every 10 x 10 km block (mangrove.grid) with mangrove in Cuba according to any of three
maps of 2020:
  data/processed/labels/votes_2020/<block>.tif  which maps see mangrove, as bits: 1 GMW v4.0.19,
                                                2 ESA WorldCover (class 95), 4 HGMF; 0 none of them
  data/processed/labels/2020/<block>.tif        1 mangrove (GMW and at least one other map), 0 no
                                                mangrove (no map), 255 ignore (the maps disagree)
  data/processed/labels/gmw_<year>/<block>.tif  GMW v4.1 for 2018, 2020 and 2025: 1 mangrove, 0 not
In every layer 255 also marks pixels that do not count in the block: those outside Cuba (its outline
plus 0.22 degrees, which takes in the farthest Cuban mangrove, in Jardines de la Reina at ~0.20, and
leaves out Cayo Lobos, Bahamas, at 0.26) and those where blocks overlap that count in the other block
(mangrove.grid.owned). Summing a layer over all blocks counts each place once.

It also writes data/processed/blocks.csv (zone, split and whether the block is one of the densest that
hold 70 % of the GMW mangrove, "core70") and reports/tables/labels_summary.csv, labels_by_zone.csv,
labels_by_sources.csv and labels_by_province.csv.

Run from the repository root with the project environment active:
    python scripts/labels.py
Existing files are neither downloaded nor written again, so it can be re-run after an interruption.
Downloads (free, no account): ~15 MB of GMW 2020 and ~0.5 GB of GMW v4.1 vectors from Zenodo, ~0.2 GB
of ESA WorldCover from AWS, ~0.6 GB of HGMF from Harvard Dataverse and ~9 MB of geoBoundaries from
GitHub.
"""
import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import fiona
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from shapely import STRtree, clip_by_rect, make_valid
from shapely.geometry import MultiPolygon, box, mapping, shape

from mangrove import paths
from mangrove.download import fetch, fetch_gunzip, fetch_zip_members
from mangrove.grid import BLOCK, SIZE, blocks_for, owned, read_on_block, tiles_in

CUBA_BBOX = (-85.0, 19.75, -74.0, 23.4)
CUBA_MARGIN = 0.22  # degrees around Cuba's outline that still count as Cuba
PROVINCE_MARGINS = (0.22, 0.1, 0.02)  # a place off the outline goes to the nearest province
SHARE = 0.70  # share of the GMW mangrove held by the "core70" blocks
PIXEL_HA = 0.01  # one 10 m pixel
WORKERS = min(8, os.cpu_count() or 1)

GMW2020_ZIP = "https://zenodo.org/records/12756047/files/gmw_mng_2020_v4019_gtiff.zip"
GMW41_URL = "https://zenodo.org/records/21346457/files/gmw_v4112_{year}_mng_ext_cntry_info_vec.gpkg.gz?download=1"
GMW41_YEARS = (2018, 2020, 2025)
WORLDCOVER_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/{name}"
WORLDCOVER_MANGROVE = 95
HGMF_URL = "https://dataverse.harvard.edu/api/access/datafile/6477848"  # GlobalMangrove2020.zip, CC0
GEOBOUNDARIES_URL = ("https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/CUB/{adm}/"
                     "geoBoundaries-CUB-{adm}.geojson")

GMW, WORLDCOVER, HGMF = 1, 2, 4  # vote bits
MAPS = {GMW: "GMW", WORLDCOVER: "WorldCover", HGMF: "HGMF"}
MANGROVE_VOTES = (GMW | WORLDCOVER, GMW | HGMF, GMW | WORLDCOVER | HGMF)  # label 1
NOT_COUNTED = 255
VOTES = np.arange(8)
N_MAPS = np.array([bin(v).count("1") for v in VOTES])
PROVINCE_NAMES = {"Isle of Youth": "Isla de la Juventud", "Havana": "La Habana", "Pinar del Rio": "Pinar del Río",
                  "Ciego de Avila": "Ciego de Ávila", "Sancti Spiritus": "Sancti Spíritus"}

# Zones west to east: (lon_min, lat_min, lon_max, lat_max)
ZONES = {
    "Guanahacabibes y oeste de Pinar del Río": (-85.00, 21.83, -83.62, 22.84),
    "Sur de Pinar del Río": (-84.01, 22.01, -83.12, 22.38),
    "Norte de Pinar del Río y Artemisa": (-83.52, 22.84, -83.12, 23.03),
    "Sur de Artemisa y Mayabeque": (-83.12, 22.47, -82.13, 22.75),
    "Isla de la Juventud y cayos de los Canarreos": (-83.12, 21.46, -82.03, 21.92),
    "Ciénaga de Zapata y ensenada de la Broa": (-82.23, 22.01, -81.34, 22.75),
    "Norte de Matanzas y oeste de Villa Clara": (-81.14, 22.94, -80.35, 23.31),
    "Norte de Villa Clara y Sancti Spíritus": (-80.35, 22.38, -79.27, 23.12),
    "Sur de Sancti Spíritus y Ciego de Ávila": (-79.96, 21.55, -78.87, 21.83),
    "Jardines de la Reina": (-79.17, 20.81, -78.97, 20.99),
    "Norte de Sancti Spíritus y Ciego de Ávila": (-79.27, 22.10, -78.38, 22.66),
    "Sur de Camagüey": (-78.77, 20.62, -77.68, 21.64),
    "Norte de Camagüey y Las Tunas": (-77.98, 21.18, -76.40, 21.92),
    "Golfo de Guacanayabo y delta del Cauto": (-77.59, 20.34, -76.99, 20.72),
    "Norte de Holguín": (-75.81, 20.53, -74.72, 20.81),
}
TEST = {"Sur de Pinar del Río", "Norte de Villa Clara y Sancti Spíritus", "Golfo de Guacanayabo y delta del Cauto"}
VAL = {"Isla de la Juventud y cayos de los Canarreos", "Norte de Camagüey y Las Tunas"}

state = {}  # what the worker processes read: map tiles, outlines and polygons


def cells(bounds, step):
    """Lower-left corners (lon, lat) of the step-degree cells that a lon/lat box touches."""
    w, s, e, n = bounds
    return {(x, y) for x in range(math.floor(w / step) * step, math.floor(e / step) * step + 1, step)
            for y in range(math.floor(s / step) * step, math.floor(n / step) * step + 1, step)}


def gmw_name(lon, lat):  # GMW tiles are named after their upper-left corner
    return f"GMW_N{lat + 1:02d}W{-lon:03d}_v4019_mng.tif"


def worldcover_name(lon, lat):  # WorldCover tiles are named after their lower-left corner
    return f"ESA_WorldCover_10m_2020_v100_N{lat:02d}W{-lon:03d}_Map.tif"


def outlines(path):
    """(name, polygon) of each feature of a geoBoundaries file."""
    with open(path, encoding="utf-8") as f:
        return [(f["properties"]["shapeName"], shape(f["geometry"])) for f in json.load(f)["features"]]


def polygonal(geometry):
    """A geometry made valid, keeping only its polygons (make_valid may add lines or points)."""
    geometry = make_valid(geometry)
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    return MultiPolygon([p for g in geometry.geoms if g.geom_type in ("Polygon", "MultiPolygon")
                         for p in getattr(g, "geoms", [g])])


def load_hgmf(zip_path):
    """Cuban polygons of HGMF 2020 in lon/lat. The shapefile is in an Albers projection and names
    the country of each polygon."""
    with fiona.open(f"/vsizip/{zip_path.as_posix()}/GlobalMangrove2020.shp") as src:
        return [polygonal(shape(transform_geom(src.crs_wkt, "EPSG:4326", f.geometry.__geo_interface__)))
                for f in src.filter(where="Country = 'Cuba'")]


def start_worker(sources):
    state.update(sources, hgmf_tree=STRtree(sources["hgmf"]))


def burn(shapes, block):
    """(lon/lat geometry, value) pairs drawn on a block in order, over 0."""
    w, s, e, n = block.lonlat_bounds()
    shapes = [(clip_by_rect(g, w - 0.01, s - 0.01, e + 0.01, n + 0.01), v) for g, v in shapes]
    shapes = [(transform_geom("EPSG:4326", block.crs, mapping(g)), v) for g, v in shapes if not g.is_empty]
    if not shapes:
        return np.zeros((BLOCK, BLOCK), "uint8")
    return rasterize(shapes, out_shape=(BLOCK, BLOCK), transform=block.transform(), fill=0, dtype="uint8")


def mask_on_block(tile_paths, block, value):
    """Pixels of the block equal to value in any of the given tiles."""
    out = np.zeros((BLOCK, BLOCK), bool)
    for path in tile_paths:
        out |= read_on_block(path, block, Resampling.nearest) == value
    return out


def votes_on_block(block):
    """Vote bits of the three maps on a block, NOT_COUNTED outside Cuba."""
    bounds = block.lonlat_bounds()
    gmw = [state["gmw"][n] for n in (gmw_name(*c) for c in cells(bounds, 1)) if n in state["gmw"]]
    worldcover = [state["worldcover"][worldcover_name(*c)] for c in cells(bounds, 3)]
    hgmf = [(state["hgmf"][i], 1) for i in state["hgmf_tree"].query(box(*bounds))]
    votes = (GMW * mask_on_block(gmw, block, 1) | WORLDCOVER * mask_on_block(worldcover, block, WORLDCOVER_MANGROVE)
             | HGMF * burn(hgmf, block).astype(bool)).astype("uint8")
    votes[burn([(state["cuba"], 1)], block) == 0] = NOT_COUNTED
    return votes


def has_mangrove(block):
    votes = votes_on_block(block)
    return bool(((votes > 0) & (votes != NOT_COUNTED)).any())


def write(path, array, block, description):
    """One-band GeoTIFF of a block, written under another name first so that an interrupted run
    leaves no partial file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with rasterio.open(part, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=1, dtype="uint8",
                       crs=block.crs, transform=block.transform(), nodata=NOT_COUNTED, compress="deflate",
                       tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.write(array, 1)
        dst.set_band_description(1, description)
    part.replace(path)


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def write_labels(task):
    """votes_2020 and 2020 layers of a block; neighbours are the other blocks that overlap it."""
    block, neighbours = task
    votes_path, label_path = paths.label_path("votes_2020", block.id), paths.label_path("2020", block.id)
    if votes_path.exists() and label_path.exists():
        return
    votes = votes_on_block(block)
    votes[~owned(block, neighbours)] = NOT_COUNTED
    label = np.full_like(votes, NOT_COUNTED)
    label[votes == 0] = 0
    label[np.isin(votes, MANGROVE_VOTES)] = 1
    write(votes_path, votes, block, "maps with mangrove: 1 GMW, 2 WorldCover, 4 HGMF; 255 not counted")
    write(label_path, label, block, "1 mangrove, 0 no mangrove, 255 ignore or not counted")


def rasterize_on_block(layer, block):
    """Polygons of an open vector layer burnt (value 1) onto a block."""
    shapes = [(transform_geom(layer.crs_wkt, block.crs, f.geometry.__geo_interface__), 1)
              for f in layer.filter(bbox=block.lonlat_bounds())]
    if not shapes:
        return np.zeros((BLOCK, BLOCK), "uint8")
    return rasterize(shapes, out_shape=(BLOCK, BLOCK), transform=block.transform(), fill=0, dtype="uint8")


def write_gmw41(task):
    block, year, gpkg = task
    path = paths.label_path(f"gmw_{year}", block.id)
    if path.exists():
        return
    with fiona.open(gpkg) as layer:
        gmw = rasterize_on_block(layer, block)
    gmw[read(paths.label_path("votes_2020", block.id)) == NOT_COUNTED] = NOT_COUNTED
    write(path, gmw, block, f"GMW v4.1 {year}: 1 mangrove, 0 no mangrove, 255 not counted")


def tally(block):
    """Counted pixels of a block per province (rows, 0 = none) and vote value (columns), and GMW v4.1
    mangrove pixels per year."""
    votes = read(paths.label_path("votes_2020", block.id))
    counted = votes != NOT_COUNTED
    province = burn(state["provinces"], block)[counted].astype(int)
    by_province = np.bincount(province * 8 + votes[counted], minlength=8 * (state["n_provinces"] + 1))
    gmw41 = [int((read(paths.label_path(f"gmw_{year}", block.id)) == 1).sum()) for year in GMW41_YEARS]
    return by_province.reshape(-1, 8), gmw41


def run(pool, fn, items, what):
    """pool.map with a progress line every ~10 %."""
    out = []
    for i, result in enumerate(pool.map(fn, items, chunksize=4), 1):
        out.append(result)
        if i % max(len(items) // 10, 1) == 0 or i == len(items):
            print(f"   {what} {i}/{len(items)}", flush=True)
    return out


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


def overlapping(blocks):
    """For each block, the other blocks whose lon/lat boxes overlap it."""
    b = np.array([x.lonlat_bounds() for x in blocks])
    return [[blocks[j] for j in np.flatnonzero((b[:, 0] < e) & (b[:, 2] > w) & (b[:, 1] < n) & (b[:, 3] > s)) if j != i]
            for i, (w, s, e, n) in enumerate(b)]


def has(bit):
    return (VOTES & bit) > 0


def areas(h):
    """Hectares of each map and of their agreement, from counted pixels per vote value."""
    def ha(votes):
        return round(float(h[votes].sum()) * PIXEL_HA)
    return {"gmw_ha": ha(has(GMW)), "worldcover_ha": ha(has(WORLDCOVER)), "hgmf_ha": ha(has(HGMF)),
            "any_map_ha": ha(VOTES > 0), "label_ha": ha(np.isin(VOTES, MANGROVE_VOTES)),
            "two_or_more_ha": ha(N_MAPS >= 2), "all_three_ha": ha(VOTES == 7)}


def ious(h):
    """Intersection over union of each pair of maps."""
    return {f"iou_{MAPS[a].lower()}_{MAPS[b].lower()}": f"{h[has(a) & has(b)].sum() / max(h[has(a) | has(b)].sum(), 1):.3f}"
            for a, b in ((GMW, WORLDCOVER), (GMW, HGMF), (WORLDCOVER, HGMF))}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    print("1/7 Cuba's outline (geoBoundaries) and candidate blocks", flush=True)
    adm = {a: fetch(GEOBOUNDARIES_URL.format(adm=a), paths.RAW / "geoboundaries" / f"geoBoundaries-CUB-{a}.geojson")
           for a in ("ADM0", "ADM1")}
    cuba = outlines(adm["ADM0"])[0][1].buffer(CUBA_MARGIN)
    provinces = outlines(adm["ADM1"])
    candidates = [b for b in blocks_for(tiles_in(CUBA_BBOX)) if cuba.intersects(box(*b.lonlat_bounds()))]

    print("2/7 GMW 2020 (Zenodo), WorldCover (AWS) and HGMF (Harvard Dataverse)", flush=True)
    names = [gmw_name(lon, lat) for lat in range(19, 24) for lon in range(-86, -74)]
    gmw = {p.name: p for p in fetch_zip_members(GMW2020_ZIP, names, paths.RAW / "gmw")}
    wc_names = sorted({worldcover_name(*c) for b in candidates for c in cells(b.lonlat_bounds(), 3)})
    worldcover = {n: fetch(WORLDCOVER_URL.format(name=n), paths.RAW / "worldcover" / n) for n in wc_names}
    hgmf = load_hgmf(fetch(HGMF_URL, paths.RAW / "hgmf" / "GlobalMangrove2020.zip"))
    sources = {"gmw": gmw, "worldcover": worldcover, "hgmf": hgmf, "cuba": cuba, "n_provinces": len(provinces),
               "provinces": [(g.buffer(m), i + 1) for m in PROVINCE_MARGINS for i, (_, g) in enumerate(provinces)]}

    with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=(sources,)) as pool:
        print(f"3/7 Blocks with mangrove in any map, of {len(candidates)} candidates", flush=True)
        found = run(pool, has_mangrove, candidates, "blocks")
        blocks = sorted((b for b, f in zip(candidates, found) if f), key=lambda b: b.center_lonlat()[0])

        print(f"4/7 Labels 2020 of {len(blocks)} blocks", flush=True)
        run(pool, write_labels, list(zip(blocks, overlapping(blocks))), "blocks")

        print("5/7 GMW v4.1 2018, 2020, 2025 (Zenodo)", flush=True)
        for year in GMW41_YEARS:
            gpkg = fetch_gunzip(GMW41_URL.format(year=year),
                                paths.RAW / "gmw_v4112" / f"gmw_v4112_{year}_mng_ext_cntry_info_vec.gpkg")
            run(pool, write_gmw41, [(b, year, str(gpkg)) for b in blocks], str(year))

        print("6/7 Areas per block", flush=True)
        tallies = run(pool, tally, blocks, "blocks")

    print("7/7 Zones, regions and tables", flush=True)
    by_block = [t[0].sum(0) for t in tallies]
    gmw_ha = np.array([h[has(GMW)].sum() * PIXEL_HA for h in by_block])
    order = np.argsort(-gmw_ha)
    n_core = int(np.searchsorted(np.cumsum(gmw_ha[order]), SHARE * gmw_ha.sum())) + 1
    core = set(order[:n_core].tolist())
    centers = [b.center_lonlat() for b in blocks]
    zones = [zone_of(*c) for c in centers]
    splits = splits_for(centers, zones)
    province_names = ["Sin provincia", *(PROVINCE_NAMES.get(n, n) for n, _ in provinces)]

    rows = []
    for i, (b, (lon, lat), z, s, (by_province, _)) in enumerate(zip(blocks, centers, zones, splits, tallies)):
        mangrove = by_province[:, 1:].sum(1)
        p = int(np.argmax(mangrove if mangrove.any() else by_province.sum(1)))
        rows.append({"block_id": b.id, "tile": b.tile, "row": b.row, "col": b.col, "epsg": b.epsg, "left": b.left,
                     "top": b.top, "lon": f"{lon:.4f}", "lat": f"{lat:.4f}", "zone": z, "split": s,
                     "core70": int(i in core), "province": province_names[p],
                     "gmw_2020_ha": f"{gmw_ha[i]:.1f}", **{k: v for k, v in areas(by_block[i]).items()
                                                            if k in ("any_map_ha", "label_ha")}})
    write_csv(paths.BLOCKS_CSV, rows)

    def gmw41_ha(indices):
        return {f"gmw41_{y}_ha": round(sum(tallies[i][1][k] for i in indices) * PIXEL_HA)
                for k, y in enumerate(GMW41_YEARS)}

    zone_rows = []
    for z in [*ZONES, "Total"]:
        idx = [i for i, zz in enumerate(zones) if z in (zz, "Total")]
        if not idx:
            continue
        h = sum(by_block[i] for i in idx)
        a = areas(h)
        zone_rows.append({"zone": z, "split": "" if z == "Total" else "test" if z in TEST else "val" if z in VAL
                          else "train", "blocks": len(idx), "core70_blocks": sum(i in core for i in idx),
                          "buffer_blocks": sum(splits[i] == "buffer" for i in idx), **a,
                          "ignore_pct": f"{100 * (1 - a['label_ha'] / max(a['any_map_ha'], 1)):.1f}", **gmw41_ha(idx)})
    write_csv(paths.TABLES / "labels_by_zone.csv", zone_rows)

    total = sum(by_block)
    any_map = total[VOTES > 0].sum()
    write_csv(paths.TABLES / "labels_by_sources.csv", [
        {"maps": " + ".join(name for bit, name in MAPS.items() if v & bit), "ha": round(total[v] * PIXEL_HA),
         "pct_of_any_map": f"{100 * total[v] / any_map:.1f}", "label": 1 if v in MANGROVE_VOTES else "ignore"}
        for v in sorted(range(1, 8), key=lambda v: -total[v])])

    by_province = sum(t[0] for t in tallies)
    write_csv(paths.TABLES / "labels_by_province.csv", [
        {"province": name, **areas(h), **ious(h)} for name, h in [*zip(province_names, by_province), ("Total", total)]
        if h[1:].sum() > 0])

    summary = {**{f"cuba_{k}": v for k, v in areas(total).items()}, **ious(total),
               **{f"cuba_{k}": v for k, v in gmw41_ha(range(len(blocks))).items()},
               "counted_km2": round(total.sum() * 1e-4), "candidate_blocks": len(candidates), "blocks": len(blocks),
               "blocks_km2": round(len(blocks) * SIZE ** 2 / 1e6), "core70_blocks": n_core,
               "core70_gmw_share": f"{gmw_ha[order[:n_core]].sum() / gmw_ha.sum():.3f}",
               **{f"{s}_blocks": splits.count(s) for s in ("train", "val", "test", "buffer")}}
    write_csv(paths.TABLES / "labels_summary.csv", [{"metric": k, "value": v} for k, v in summary.items()])
    print(f"Done: {len(blocks)} blocks; GMW {summary['cuba_gmw_ha']:,} ha, label 1 {summary['cuba_label_ha']:,} ha")


if __name__ == "__main__":
    main()
