"""What the evolution scripts (stage 5, docs/evolution.md) share: the U-Net's maps of every season of a block over the
pixels that can be compared, GMW v4.1 of the matching years, and the grouping and writing of the tables.

The maps are the U-Net's (scripts/unet_predict.py), with calibrated probabilities (scripts/unet_calibrate.py): the
HMM of step 3 reads band 1 as a probability. The Random Forest's maps (scripts/rf_predict.py) are only compared in
step 1, when they exist; nothing else depends on them.

Comparable pixels: counted once (mangrove.dataset.counted), with inputs in every season of the U-Net's maps and at
least MIN_CLEAR clear dates in the composite of every season, as in scripts/rf_test.py's rf_area_by_season.csv. Every
table of stage 5 is computed over these same pixels, so seasons and GMW years compare directly.
"""
import csv

import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import NODATA, SEASONS, counted

MODEL = "unet"
OTHER = "rf"  # compared in step 1 when its maps exist
GMW_OF = {"2017-18": "gmw_2018", "2019-20": "gmw_2020", "2024-25": "gmw_2025"}  # GMW v4.1 of each season's year
GMW_LAYERS = tuple(GMW_OF.values())
NONE = 255  # no input, in band 1 and 2 of the maps
MIN_CLEAR = 2
PIXEL_HA = 0.01
HAZE = 0.08  # blue reflectance above which a pixel of a composite is taken as hazy or cloudy (mangrove canopy: ~0.02)


def read_band(path, band):
    with rasterio.open(path) as src:
        return src.read(band)


def map_threshold(model, season, block_id):
    """The threshold of a model's map in percent, on the scale of band 1: the calibrated one for a calibrated map."""
    with rasterio.open(paths.prediction_path(model, season, block_id)) as src:
        tags = src.tags()
    return round(100 * float(tags.get("threshold_calibrated", tags["threshold"])))


def load(block_id, models=(MODEL,)):
    """(comparable, prob, gmw) of a block: the comparable pixels (bool), the probability of mangrove in percent of
    each of models and season ({(model, season): uint8}, NONE where an input is missing) and GMW of each year
    ({layer: bool}). Only the U-Net's maps define the comparable pixels."""
    comparable = counted(block_id).copy()
    prob = {}
    for model in models:
        for s in SEASONS:
            prob[model, s] = read_band(paths.prediction_path(model, s, block_id), 1)
            if model == MODEL:
                comparable &= prob[model, s] != NONE
    for s in SEASONS:
        with rasterio.open(paths.composite_path(s, block_id)) as src:
            comparable &= src.read(src.descriptions.index("clear_dates") + 1) >= MIN_CLEAR
    gmw = {layer: read_band(paths.label_path(layer, block_id), 1) == 1 for layer in GMW_LAYERS}
    return comparable, prob, gmw


def hazy(block_id, season):
    """Pixels of a season's composite that look hazy or cloudy: blue reflectance above HAZE. Leftover cloud and haze
    raise the blue; a canopy that lost its leaves does not. Bright sand, salt flats and buildings pass it too, in every
    season alike; they are not mangrove in any."""
    with rasterio.open(paths.composite_path(season, block_id)) as src:
        i = src.descriptions.index("blue")
        blue = src.read(i + 1)
        return (blue != NODATA) & (blue * src.scales[i] > HAZE)


def mapped_by(model, blocks):
    """The tags of a model's maps if it has mapped every season of every block with a single model, else None."""
    tags = {}
    for s in SEASONS:
        for r in blocks:
            path = paths.prediction_path(model, s, r["block_id"])
            if not path.exists():
                return None
            with rasterio.open(path) as src:
                t = src.tags()
            tags.setdefault(t.get("model"), t)
    return next(iter(tags.values())) if len(tags) == 1 else None


def check_maps(blocks):
    """Exit unless the U-Net has mapped every season of every block, with a single calibrated model."""
    tags = mapped_by(MODEL, blocks)
    if tags is None:
        raise SystemExit(f"The {MODEL} maps are missing for some block or season, or come from different models: run "
                         f"scripts/{MODEL}_predict.py --season ... for every season")
    if "calibration" not in tags:
        raise SystemExit(f"The {MODEL} maps are not calibrated: run scripts/unet_calibrate.py, then "
                         f"scripts/{MODEL}_predict.py for every season again")


def grouped(blocks):
    """(region, zone, split, blocks) by zone and split, in the order of blocks.csv, then by region and in all."""
    groups = [*dict.fromkeys((r["region"], r["zone"], r["split"]) for r in blocks),
              *((region, "Total", "") for region in dict.fromkeys(r["region"] for r in blocks)), ("", "Total", "")]
    return [(region, zone, split, [r for r in blocks if region in (r["region"], "") and
                                   (zone == "Total" or (r["zone"], r["split"]) == (zone, split))])
            for region, zone, split in groups]


def pct(a, b):
    """100 a / b, to one decimal; NaN when b is 0."""
    return round(100 * float(a) / float(b), 1) if b else float("nan")


def ha(pixels):
    return round(float(pixels) * PIXEL_HA)


def write_table(name, rows):
    """A table of reports/tables, with 4 decimals."""
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def sum_of(tallies, ids, key):
    return sum(np.asarray(tallies[b][key]) for b in ids)
