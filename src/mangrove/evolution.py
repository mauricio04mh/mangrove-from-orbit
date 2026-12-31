"""What the evolution scripts (stage 5, docs/evolution.md) share: the maps of every season of a block over the pixels
that can be compared, GMW v4.1 of the matching years, and the grouping and writing of the tables.

Comparable pixels: counted once (mangrove.dataset.counted), with inputs in every season for both models and at least
MIN_CLEAR clear dates in the composite of every season, as in scripts/rf_test.py's rf_area_by_season.csv. Every table
of stage 5 is computed over these same pixels, so seasons, models and GMW years compare directly.
"""
import csv

import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import NODATA, SEASONS, counted

MODELS = ("unet", "rf")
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
    """The threshold of a model's map, in percent as band 1 stores the probability."""
    with rasterio.open(paths.prediction_path(model, season, block_id)) as src:
        return round(100 * float(src.tags()["threshold"]))


def load(block_id):
    """(comparable, prob, gmw) of a block: the comparable pixels (bool), the probability of mangrove in percent of
    each model and season ({(model, season): uint8}, NONE where an input is missing) and GMW of each year
    ({layer: bool})."""
    comparable = counted(block_id).copy()
    prob = {}
    for model in MODELS:
        for s in SEASONS:
            prob[model, s] = read_band(paths.prediction_path(model, s, block_id), 1)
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


def check_maps(blocks):
    """Exit unless both models have mapped every season of every block, each with a single model."""
    for model in MODELS:
        tags = set()
        for s in SEASONS:
            for r in blocks:
                path = paths.prediction_path(model, s, r["block_id"])
                if not path.exists():
                    raise SystemExit(f"No {model} map of {r['block_id']} for {s}: run scripts/{model}_predict.py "
                                     f"--season {s} first")
                with rasterio.open(path) as src:
                    tags.add(src.tags().get("model"))
        if len(tags) != 1:
            raise SystemExit(f"The {model} maps come from {len(tags)} different models: map every season again")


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
