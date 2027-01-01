"""Validation, step 1: draw the stratified random sample of reference points and cut their image chips.

The reference for change and area has to come from people looking at the imagery, not from GMW (a map with its own
errors). This draws a stratified random sample of pixels (Olofsson et al. 2014, "Good practices for estimating area and
assessing accuracy of land change") from the U-Net change maps of stage 5 (data/processed/change/unet/, written by
scripts/evolution_maps.py of PR #13), so that the labels give unbiased estimates of the change area and of the map's
accuracy, and of GMW's too, as each point also keeps GMW's value.

Strata, per region, over the clean period 2019-20 -> 2024-25 (the north's 2017-18 composite is hazy), from the first
that applies: our gain, our loss, change in GMW 2020 -> 2025 where ours is stable (where the two disagree most),
stable mangrove, stable no-mangrove within NEAR pixels of mangrove in any map (where an omitted gain would hide), and
the rest. Each stratum gets PER_STRATUM points (or all its pixels if fewer), drawn without replacement with equal
probability among its comparable pixels. Every point is labelled in all three seasons, so 2017-18 is checked too.

Writes, in annotations/validation/:
  points.csv  what the labellers see: id (random order, so the order tells nothing), lon, lat
  design.csv  what they must not see: per point the region, stratum, the stratum's pixels (stratum_pixels) and
              points (stratum_points), block, row, col, and our maps (unet_<season>) and GMW's (gmw_<year>) there

and the chips, in data/processed/validation_chips/ (not in git; zip the folder to share it):
  <id>_<season>_<true|false>_<near|wide>.png  the composite of each season in true colour (red, green, blue) or false
              colour (near infrared, red, green: healthy canopy is red), near (NEAR_SIZE px, the point in the centre)
              or wide (WIDE_SIZE px), with one fixed stretch for every season so their brightness can be compared

Run from the repository root after scripts/evolution_maps.py; then label with scripts/validation_app.py:
    python scripts/validation_sample.py
"""
import csv
import sys

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import maximum_filter

from mangrove import paths
from mangrove.dataset import SEASONS, load_blocks, read_around

SEED = 2025
STRATA = ("gain", "loss", "gmw_change", "stable_mangrove", "near_no_mangrove", "far_no_mangrove")
PER_STRATUM = {"gain": 40, "loss": 40, "gmw_change": 40, "stable_mangrove": 40, "near_no_mangrove": 30,
               "far_no_mangrove": 10}
GMW_YEARS = ("2018", "2020", "2025")
NEAR = 30  # pixels (300 m)
NEAR_SIZE, WIDE_SIZE = 48, 160  # chip sides in pixels: 480 m and 1.6 km
STRETCH = {"true": (("red", 0.10), ("green", 0.10), ("blue", 0.10)),
           "false": (("nir", 0.40), ("red", 0.10), ("green", 0.10))}  # reflectance shown as full brightness
GAMMA = 1.4  # brightens the dark canopy a little
BAND_INDEX = {"blue": 0, "green": 1, "red": 2, "nir": 3}
NONE = 255
OUT = paths.ANNOTATIONS / "validation"
CHIPS = paths.PROCESSED / "validation_chips"


def change_path(block_id):
    return paths.CHANGE / "unet" / f"{block_id}.tif"


def layers(block_id):
    """Our three filtered maps (seasons x rows x cols, NONE where not comparable or not counted in the block) and GMW's
    three layers."""
    with rasterio.open(change_path(block_id)) as src:
        ours = src.read([1, 2, 3])
    gmw = []
    for year in GMW_YEARS:
        with rasterio.open(paths.label_path(f"gmw_{year}", block_id)) as src:
            gmw.append(src.read(1))
    return ours, np.stack(gmw)


def strata(ours, gmw):
    """Stratum of every pixel: its index in STRATA, or -1 where it is not comparable."""
    a, b = ours[1], ours[2]
    valid = (a != NONE) & (b != NONE)
    out = np.full(a.shape, -1, "int8")
    mangrove_anywhere = ((ours == 1) & (ours != NONE)).any(0) | (gmw == 1).any(0)
    near = maximum_filter(mangrove_anywhere, size=2 * NEAR + 1)
    gmw_change = (gmw[1] <= 1) & (gmw[2] <= 1) & (gmw[1] != gmw[2])
    rules = [(a == 0) & (b == 1), (a == 1) & (b == 0), gmw_change, (a == 1) & (b == 1), near, np.ones_like(near)]
    for k in reversed(range(len(STRATA))):  # the first rule that applies wins: write the last first
        out[valid & rules[k]] = k
    return out


def chip(x, row, col, size, composition):
    """An RGB uint8 image of size x size around (row, col) of x (bands x rows x cols reflectance, NaN where missing)."""
    half = size // 2
    window = x[:, row - half:row - half + size, col - half:col - half + size]
    rgb = np.stack([np.clip(window[BAND_INDEX[band]] / top, 0, 1) for band, top in STRETCH[composition]])
    image = (255 * rgb ** (1 / GAMMA)).round()
    image[:, np.isnan(window[:3]).any(0) | np.isnan(window[3])] = 128  # missing: mid gray
    return Image.fromarray(np.moveaxis(image, 0, -1).astype("uint8"))


def main():
    blocks = load_blocks()
    missing = [r["block_id"] for r in blocks if not change_path(r["block_id"]).exists()]
    if missing:
        sys.exit(f"No change map for {len(missing)} blocks (e.g. {missing[0]}): run scripts/evolution_maps.py first")
    rng = np.random.default_rng(SEED)

    print(f"Counting the strata of {len(blocks)} blocks", flush=True)
    counts = {}  # (region, stratum) -> pixels per block, in the order of blocks
    for i, r in enumerate(blocks):
        s = strata(*layers(r["block_id"]))
        for k, name in enumerate(STRATA):
            counts.setdefault((r["region"], name), np.zeros(len(blocks), "int64"))[i] = (s == k).sum()

    print("Drawing the sample", flush=True)
    wanted = {}  # block index -> [(region, stratum), ...] one entry per point to draw there
    for (region, name), per_block in counts.items():
        n = min(PER_STRATUM[name], int(per_block.sum()))
        for i, m in enumerate(rng.multivariate_hypergeometric(per_block, n)):  # simple random sample of the pixels
            wanted.setdefault(i, []).extend([(region, name)] * int(m))

    points = []
    for i, todo in sorted(wanted.items()):
        r = blocks[i]
        ours, gmw = layers(r["block_id"])
        s = strata(ours, gmw)
        with rasterio.open(change_path(r["block_id"])) as src:
            transform, crs = src.transform, src.crs
        to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        for region, name in dict.fromkeys(todo):
            k = STRATA.index(name)
            flat = np.flatnonzero(s == k)
            for idx in rng.choice(flat, todo.count((region, name)), replace=False):
                row, col = divmod(int(idx), s.shape[1])
                x, y = rasterio.transform.xy(transform, row, col)
                lon, lat = to_lonlat.transform(x, y)
                points.append({"region": region, "stratum": name, "block_id": r["block_id"], "row": row, "col": col,
                               "lon": round(lon, 6), "lat": round(lat, 6),
                               **{f"unet_{season}": int(ours[j, row, col]) for j, season in enumerate(SEASONS)},
                               **{f"gmw_{year}": int(gmw[j, row, col]) for j, year in enumerate(GMW_YEARS)}})

    order = rng.permutation(len(points))
    for n, j in enumerate(order, 1):
        points[j]["id"] = f"P{n:03d}"
    points = [points[j] for j in order]
    for p in points:
        p["stratum_pixels"] = int(counts[p["region"], p["stratum"]].sum())
        p["stratum_points"] = sum(q["region"] == p["region"] and q["stratum"] == p["stratum"] for q in points)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "points.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "lon", "lat"], extrasaction="ignore")
        w.writeheader()
        w.writerows(points)
    columns = ["id", "region", "stratum", "stratum_pixels", "stratum_points", "block_id", "row", "col", "lon", "lat",
               *[f"unet_{s}" for s in SEASONS], *[f"gmw_{y}" for y in GMW_YEARS]]
    with open(OUT / "design.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(points)

    print(f"Cutting the chips of {len(points)} points", flush=True)
    CHIPS.mkdir(parents=True, exist_ok=True)
    margin = WIDE_SIZE // 2
    for block_id in dict.fromkeys(p["block_id"] for p in points):
        mine = [p for p in points if p["block_id"] == block_id]
        for season in SEASONS:
            x = read_around(block_id, margin, season)
            for p in mine:
                for composition in STRETCH:
                    for zoom, size in (("near", NEAR_SIZE), ("wide", WIDE_SIZE)):
                        chip(x, p["row"] + margin, p["col"] + margin, size, composition).save(
                            CHIPS / f"{p['id']}_{season}_{composition}_{zoom}.png", optimize=True)

    print(f"   {len(points)} points in {OUT}, chips in {CHIPS}")
    for region in dict.fromkeys(r["region"] for r in blocks):
        print(f"   {region}: " + ", ".join(
            f"{name} {sum(p['region'] == region and p['stratum'] == name for p in points)} of "
            f"{int(counts[region, name].sum()):,} px" for name in STRATA))


if __name__ == "__main__":
    main()
