"""Cloud-free Sentinel-2 composites of our own, one per block and dry season (stage 2).

For each block and season this writes
  data/processed/composites/<season>/<block>.tif
on the block's 10 m grid, the same grid as its labels, with 7 bands stored as int16:
  blue, green, red, nir      B02, B03, B04, B08 surface reflectance (10 m)                x 10000
  swir16, swir22             B11, B12 surface reflectance, 20 m brought to 10 m (bilinear) x 10000
  clear_dates                how many clear dates went into the pixel's median            x 1
and -32768 where a band has no data. The band names are those of mangrove.dataset.BANDS, so
mangrove.dataset.read(block_id, season="2019-20") (on the branches that have it) reads these files too (it returns the 7 bands; a
model uses the first 6). The dates and scenes used go in the file's metadata.

Seasons run from 1 November to 30 April: 2017-18, 2019-20 and 2024-25. Scenes come from Earth Search
(sentinel-2-c1-l2a), only those of the block's own MGRS tile, so the bands are already on the block's grid.
For each block:
  1. the SCL layer of every candidate scene is read over the block only (20 m, a few hundred KB), and the
     DATES dates with the most clear pixels are kept. The catalogue's cloud cover is for the whole scene and
     misleads;
  2. the 6 bands are read over the block only (~7 MB per date) and turned into reflectance with each scene's
     own scale and offset (since January 2022 ESA adds 1000 to the values). A date whose files cannot be read
     (a damaged file in the archive) is replaced by the next clearest one;
  3. no data (0), saturated (1), cloud shadow (3), cloud (8, 9) and cirrus (10) are masked; water (6) is kept;
  4. the median of the clear dates is taken, pixel by pixel and band by band.
What is read is kept in memory and dropped after each block: only the composite is saved.

reports/tables/composites_qc.csv gets one row per block and season: scenes found, dates used, their clear
share over the block, and the share of the block with 0, 1 or 2+ clear dates.

Run from the repository root after scripts/labels.py (it needs data/processed/blocks.csv):
    python scripts/composites.py 2019-20                       every block of blocks.csv (only core70 if it has it)
    python scripts/composites.py 2019-20 --limit 3             the 3 richest of them, to try it out
    python scripts/composites.py 2019-20 --blocks 17QME_r04_c06 17QME_r05_c06
Without blocks.csv, a block can be named by a point it contains (lon lat), e.g. Zapata, as in the MVP:
    python scripts/composites.py 2019-20 --point -81.60 22.25
Existing files are not written again, so an interrupted run goes on where it stopped.
"""
import argparse
import csv
import os
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from mangrove import paths
from mangrove.download import s2_items
from mangrove.grid import BLOCK, RES, SIZE, Block

NODATA = -32768  # same no-data code as mangrove.dataset

SEASONS = {"2017-18": "2017-11-01/2018-04-30",
           "2019-20": "2019-11-01/2020-04-30",
           "2024-25": "2024-11-01/2025-04-30"}
BANDS = ("blue", "green", "red", "nir", "swir16", "swir22")  # Earth Search asset names, also mangrove.dataset.BANDS
TWENTY_M = {"swir16", "swir22"}
SCALE = 1e-4  # stored value x SCALE = reflectance
DATES = 4  # dates per block and season (2017-18 has few clear scenes and may get only 3)
MIN_CLEAR = 0.05  # a date with less than this share of clear pixels over the block is never used
SCL_MASKED = (0, 1, 3, 8, 9, 10)  # no data, saturated, cloud shadow, cloud medium and high, cirrus; water (6) is kept
GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_USERAGENT": "open-data-fetch/0.1", "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2"}
QC_CSV = paths.TABLES / "composites_qc.csv"
QC_FIELDS = ("season", "block_id", "scenes", "dates", "clear_by_date", "share_0", "share_1", "share_2plus",
             "seconds")
SEARCH_RETRIES = 5
READ_TRIES = 5  # attempts per band read before the block is given up for this run
BLOCK_TRIES = 2  # attempts per block before it is skipped (it is tried again on the next run)


def composite_path(season, block_id):
    return paths.COMPOSITES / season / f"{block_id}.tif"


def load_blocks():
    """Rows of data/processed/blocks.csv, each with its Block under "block". Works with the blocks.csv of any
    branch: it only needs block_id, tile, row, col, epsg, left, top and gmw_2020_ha."""
    with open(paths.BLOCKS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["block"] = Block(r["tile"], int(r["row"]), int(r["col"]), int(r["epsg"]), float(r["left"]), float(r["top"]))
    return rows


def scenes(tile, blocks, season):
    """Earth Search items of one MGRS tile in a season, one per date (several blocks share the search)."""
    w = min(b.lonlat_bounds()[0] for b in blocks)
    s = min(b.lonlat_bounds()[1] for b in blocks)
    e = max(b.lonlat_bounds()[2] for b in blocks)
    n = max(b.lonlat_bounds()[3] for b in blocks)
    for attempt in range(SEARCH_RETRIES):
        try:
            items = s2_items(bbox=(w, s, e, n), datetime=SEASONS[season])
            break
        except Exception:
            if attempt == SEARCH_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)
    by_date = {}
    for item in items:
        if item.properties.get("grid:code") != f"MGRS-{tile}":
            continue
        # The same date can come twice (reprocessed scenes): keep the latest processing
        date = item.datetime.date()
        key = (item.properties.get("s2:processing_baseline", ""), item.properties.get("updated", ""))
        if date not in by_date or key > by_date[date][0]:
            by_date[date] = (key, item)
    return [item for _, item in sorted((d, v[1]) for d, v in by_date.items())]


def read_band(href, block, resampling, res=RES):
    """Band 1 of a scene asset over a block, on its grid at res metres (raw values, 0 = no data).

    A slow or unstable link can cut a tile short ("got 764430 bytes, expected 1118118"), which GDAL's own HTTP
    retries do not catch: the read is tried again from scratch, up to READ_TRIES times, waiting longer each time."""
    n = SIZE // res
    for attempt in range(1, READ_TRIES + 1):
        try:
            with rasterio.open(href) as src, WarpedVRT(src, crs=block.crs, transform=block.transform(res), width=n,
                                                       height=n, resampling=resampling, src_nodata=0, nodata=0) as vrt:
                return vrt.read(1)
        except rasterio.errors.RasterioIOError:
            if attempt == READ_TRIES:
                raise
            time.sleep(5 * attempt)


def scale_offset(asset):
    """Scale and offset that turn an asset's values into reflectance (raster:bands of Earth Search)."""
    bands = asset.extra_fields.get("raster:bands") or [{}]
    return float(bands[0].get("scale", SCALE)), float(bands[0].get("offset", 0.0))


def rank_dates(items, block):
    """Every item with at least MIN_CLEAR clear pixels over the block, by its SCL at 20 m, clearest first:
    [(item, clear share)]. An item whose SCL cannot be read is left out (and said so)."""
    scored, unread = [], 0
    for item in items:
        try:
            scl = read_band(item.assets["scl"].href, block, Resampling.nearest, res=20)
        except rasterio.errors.RasterioIOError as e:
            unread += 1
            print(f"   {block.id}: {item.id} left out, its SCL cannot be read ({str(e).splitlines()[-1][:80]})", flush=True)
            if unread > len(items) // 4:  # many unreadable: the link is down, not one damaged file
                raise RuntimeError(f"{unread} of {len(items)} SCL layers cannot be read; is the connection down?")
            continue
        clear = float((~np.isin(scl, SCL_MASKED)).mean())
        if clear >= MIN_CLEAR:
            scored.append((item, clear))
    scored.sort(key=lambda s: s[1], reverse=True)
    return scored


def read_date(item, block):
    """Reflectance of the 6 bands of one item over the block (NaN where masked or no data), all on the 10 m grid."""
    clear = ~np.isin(read_band(item.assets["scl"].href, block, Resampling.nearest), SCL_MASKED)  # nearest, as the MVP
    bands = np.full((len(BANDS), BLOCK, BLOCK), np.nan, "float32")
    for b, band in enumerate(BANDS):
        raw = read_band(item.assets[band].href, block, Resampling.bilinear if band in TWENTY_M else Resampling.nearest)
        scale, offset = scale_offset(item.assets[band])
        ok = clear & (raw != 0)
        bands[b][ok] = raw[ok] * scale + offset
    return bands


def composite(block, ranked):
    """7-band int16 array of a block from the DATES clearest items that can be read, the share of pixels by clear
    dates, and the [(item, clear share)] used. A date whose files are damaged or cannot be downloaded (after
    read_band's retries) is replaced by the next clearest one, instead of failing the whole block."""
    dates, used, unread = [], [], 0
    for item, share in ranked:
        if len(dates) == DATES:
            break
        try:
            dates.append(read_date(item, block))
            used.append((item, share))
        except rasterio.errors.RasterioIOError as e:
            unread += 1
            print(f"   {block.id}: {item.id} left out, it cannot be read ({str(e).splitlines()[-1][:80]})", flush=True)
    if unread and len(dates) < DATES:  # fewer dates because of read errors, not because the season has no more
        raise RuntimeError(f"only {len(dates)} of {DATES} dates could be read ({unread} failed)")
    out = np.full((len(BANDS) + 1, BLOCK, BLOCK), NODATA, "int16")
    if not dates:
        out[-1] = 0
        return out, [1.0, 0.0, 0.0], used
    stack = np.stack(dates)  # dates x bands x rows x cols
    with warnings.catch_warnings():  # pixels with no clear date give an all-NaN median: they stay no data
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(stack, axis=0)
    has = ~np.isnan(median)
    out[:-1][has] = np.clip(np.round(median[has] / SCALE), -32767, 32767)
    count = (~np.isnan(stack)).all(axis=1).sum(0)  # dates where every band of the pixel is clear and has data
    out[-1] = count
    shares = [float((count == 0).mean()), float((count == 1).mean()), float((count >= 2).mean())]
    return out, shares, used


def write(path, array, block, season, chosen):
    """GeoTIFF of a composite, written under another name first so that an interrupted run leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    count = len(BANDS) + 1
    with rasterio.open(part, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=count, dtype="int16",
                       crs=block.crs, transform=block.transform(), nodata=NODATA, compress="deflate", predictor=2,
                       tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.write(array)
        dst.scales = (SCALE,) * len(BANDS) + (1.0,)
        dst.offsets = (0.0,) * count
        for i, name in enumerate(BANDS + ("clear_dates",), 1):
            dst.set_band_description(i, name)
        dst.update_tags(season=season, source="Earth Search sentinel-2-c1-l2a",
                        dates=",".join(str(item.datetime.date()) for item, _ in chosen),
                        scenes=",".join(item.id for item, _ in chosen))
    part.replace(path)


def build(job):
    """All the blocks of one MGRS tile in one season: one search, then block after block.

    Returns (QC rows, ids of blocks that failed). A block that keeps failing (a network cut that outlasts the
    retries) is skipped, not fatal: the other blocks go on, and the next run tries it again."""
    tile, blocks, season = job
    rows, failed = [], []
    with rasterio.Env(**GDAL_ENV):
        items = None
        for block in blocks:
            path = composite_path(season, block.id)
            if path.exists():
                continue
            for attempt in range(1, BLOCK_TRIES + 1):
                try:
                    t0 = time.time()
                    items = items if items is not None else scenes(tile, blocks, season)
                    array, shares, chosen = composite(block, rank_dates(items, block))
                    write(path, array, block, season, chosen)
                    break
                except Exception as e:  # network errors of every kind; anything else shows up the same way in the log
                    print(f"   {season} {block.id}: attempt {attempt} failed ({e.__class__.__name__}: "
                          f"{str(e).splitlines()[0][:120]})", flush=True)
            else:
                failed.append(block.id)
                print(f"   {season} {block.id}: SKIPPED, run the same command again to retry it", flush=True)
                continue
            rows.append({"season": season, "block_id": block.id, "scenes": len(items),
                         "dates": " ".join(str(item.datetime.date()) for item, _ in chosen),
                         "clear_by_date": " ".join(f"{c:.2f}" for _, c in chosen),
                         "share_0": f"{shares[0]:.4f}", "share_1": f"{shares[1]:.4f}",
                         "share_2plus": f"{shares[2]:.4f}", "seconds": round(time.time() - t0)})
            print(f"   {season} {block.id}: {len(chosen)} dates of {len(items)}, "
                  f"{100 * shares[0]:.1f} % without a clear date, {rows[-1]['seconds']} s", flush=True)
    return rows, failed


def qc_from_file(season, block_id):
    """A QC row rebuilt from a finished composite (for files whose row was lost when a run stopped early).
    The scene count and the clear share by date are not stored in the file, so they stay empty."""
    with rasterio.open(composite_path(season, block_id)) as src:
        count = src.read(src.count)
        dates = src.tags().get("dates", "")
    return {"season": season, "block_id": block_id, "scenes": "", "dates": dates.replace(",", " "),
            "clear_by_date": "", "share_0": f"{(count == 0).mean():.4f}", "share_1": f"{(count == 1).mean():.4f}",
            "share_2plus": f"{(count >= 2).mean():.4f}", "seconds": ""}


def epsg_of(item):
    """EPSG code of an item: proj:code in recent pystac, proj:epsg in older ones (pystac < 1.12, Python 3.9)."""
    code = item.properties.get("proj:code")
    return int(code.removeprefix("EPSG:")) if code else int(item.properties["proj:epsg"])


def block_at(lon, lat):
    """The block of a point's own Sentinel-2 tile (the first one the catalogue gives), without blocks.csv."""
    items = s2_items(intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=SEASONS["2019-20"], max_items=20)
    zone = 32601 + int((lon + 180) // 6)  # prefer the tile in the point's own UTM zone
    items.sort(key=lambda it: epsg_of(it) != zone)
    item = items[0]
    tile = item.properties["grid:code"].removeprefix("MGRS-")
    epsg = epsg_of(item)
    t = item.assets["nir"].extra_fields["proj:transform"]
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(lon, lat)
    row, col = int((t[5] - y) // SIZE), int((x - t[2]) // SIZE)
    return Block(tile, row, col, epsg, t[2] + col * SIZE, t[5] - row * SIZE)


def chosen_blocks(args):
    if args.point:
        return [block_at(*args.point)]
    rows = load_blocks()
    if "core70" in (rows[0] if rows else {}) and not args.all:  # Camilo's blocks.csv lists every mangrove block
        rows = [r for r in rows if r["core70"] == "1" or (args.inputs and r.get("split") == "test")]
    if args.blocks:
        wanted = set(args.blocks)
        rows = [r for r in load_blocks() if r["block"].id in wanted]
        missing = wanted - {r["block"].id for r in rows}
        if missing:
            raise SystemExit(f"Not in blocks.csv: {', '.join(sorted(missing))}")
    if args.limit:  # the richest first, by GMW hectares
        rows = sorted(rows, key=lambda r: -float(r["gmw_2020_ha"] or 0))[:args.limit]
    return [r["block"] for r in rows]


def save_qc(new_rows):
    """Add the new rows to reports/tables/composites_qc.csv, replacing older rows of the same block and season."""
    rows = {}
    if QC_CSV.exists():
        with open(QC_CSV, encoding="utf-8") as f:
            rows = {(r["season"], r["block_id"]): r for r in csv.DictReader(f)}
    rows.update({(r["season"], r["block_id"]): r for r in new_rows})
    QC_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(QC_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, QC_FIELDS)
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("season", choices=SEASONS)
    p.add_argument("--blocks", nargs="+", metavar="ID", help="only these blocks of blocks.csv")
    p.add_argument("--limit", type=int, help="only the N core70 blocks with the most mangrove")
    p.add_argument("--inputs", action="store_true", help="with a blocks.csv that has core70: core70 and test blocks")
    p.add_argument("--all", action="store_true", help="every block of blocks.csv, even with a core70 column")
    p.add_argument("--point", nargs=2, type=float, metavar=("LON", "LAT"), help="the block that holds this point")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="tiles processed at once")
    args = p.parse_args()

    blocks = chosen_blocks(args)
    by_tile = defaultdict(list)
    for b in blocks:
        by_tile[b.tile].append(b)
    jobs = [(tile, group, args.season) for tile, group in sorted(by_tile.items(), key=lambda kv: -len(kv[1]))]
    print(f"Season {args.season}: {len(blocks)} blocks in {len(jobs)} Sentinel-2 tiles", flush=True)
    rows, failed = [], []
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            for future in as_completed([pool.submit(build, job) for job in jobs]):
                r, f = future.result()
                rows += r
                failed += f
                save_qc(r)  # after each tile, so a run that stops early keeps the rows it has
    else:
        for job in jobs:
            r, f = build(job)
            rows += r
            failed += f
            save_qc(r)
    known = set()
    if QC_CSV.exists():
        with open(QC_CSV, encoding="utf-8") as fh:
            known = {(r["season"], r["block_id"]) for r in csv.DictReader(fh)}
    missing = [b.id for b in blocks if composite_path(args.season, b.id).exists() and (args.season, b.id) not in known]
    save_qc([qc_from_file(args.season, i) for i in missing])
    done = [composite_path(args.season, b.id) for b in blocks]
    size = sum(f.stat().st_size for f in done if f.exists())
    print(f"Done: {sum(f.exists() for f in done)}/{len(blocks)} blocks, {size / 1e9:.2f} GB; "
          f"{len(rows) + len(missing)} new rows in {QC_CSV.relative_to(paths.ROOT)}")
    if failed:
        print(f"{len(failed)} blocks failed this time ({', '.join(failed)}): run the same command again to finish them.")


if __name__ == "__main__":
    main()
