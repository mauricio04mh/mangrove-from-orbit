"""Random Forest test.

Scores the 2019-20 maps of scripts/rf_predict.py on the test blocks, the zones kept out of training and tuning, and
adds up the mangrove they map. Writes in reports/tables:
  rf_test.csv          scores over every labelled pixel of the test blocks, all of them and each test zone (one per
                       region). For the Random Forest map (band 2) and for the baselines to beat, the index thresholds
                       chosen on val (MVI, NDVI): IoU of mangrove with its 95 % interval, F1, precision, recall and
                       overall accuracy
  rf_test_blocks.csv   confusion (tn, fp, fn, tp) of each test block and method; a group of blocks is scored with
                       mangrove.metrics.scores of the sum of theirs
  rf_area_by_zone.csv  hectares of mangrove by zone and split, with a total by region and in all: in the Random
                       Forest map, in the 2020 label (GMW and WorldCover agree), in GMW 2020, in WorldCover 2020 and
                       in either of them, and the hectares without inputs, which no model can map
  rf_area_by_season.csv  hectares of mangrove grouped alike, in the Random Forest maps of each season of SEASONS
                       (scripts/rf_predict.py --season) and in GMW v4.1 of 2018, 2020 and 2025, over the pixels
                       that can be compared: counted, with inputs and at least MIN_CLEAR clear dates in the composite
                       of every season (docs/composites.md); comparable_pct is their share of the counted pixels.
                       Written only when the current model has mapped every season

Each place counts once: the pixels that count in another block (mangrove.dataset.counted) are left out of the areas,
and out of the scores, where their label is 255. Only the test zones compare the map with the label on ground the
model never saw; in train and val the areas show how far the map is from the label where it learnt or was tuned.

Interval. Neighbouring pixels are alike, so they are not independent draws: the interval comes from resampling the
blocks of the group, BOOTSTRAP times, the same resamples for every method. With few blocks, as the 3 of Jardines del
Rey, it is rough.

Seasons. The forest learnt from 2019-20 and its threshold was chosen there; on another season, a difference may come
from the composites (their dates, the state of the vegetation), not from the mangrove. GMW, made the same way every
year, is the reference to compare against.

The label is where GMW agrees with WorldCover, and WorldCover was classified from Sentinel-2 images of 2020 like
these: the scores measure agreement with those maps, not accuracy on the ground, which the validation points of
stage 7 measure.

Test is scored once, after the model, its threshold and the filter were chosen; nothing here goes back into them.
Run from the repository root after scripts/rf_predict.py:
    python scripts/rf_test.py
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import joblib
import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import SEASON, SEASONS, counted, load_blocks, read
from mangrove.metrics import confusion, scores
from mangrove.rf import features, model_id

MODEL = "rf"
NONE = 255  # no input
PIXEL_HA = 0.01
AREAS = ("rf", "label", "gmw", "worldcover", "any_map", "no_input")
GMW_LAYERS = ("gmw_2018", "gmw_2020", "gmw_2025")
SEASON_AREAS = (*(f"rf_{s}" for s in SEASONS), *GMW_LAYERS)
MIN_CLEAR = 2  # clear dates a pixel needs in every season to be compared
BOOTSTRAP = 2000
SEED = 2020
WORKERS = min(8, os.cpu_count() or 1)


def tally(row, baselines):
    """Counted pixels of each of AREAS in a block and, in a test block, the confusion of the Random Forest map and of
    each index baseline (name: threshold)."""
    b = row["block_id"]
    with rasterio.open(paths.prediction_path(MODEL, SEASON, b)) as src:
        rf = src.read(2)
    with rasterio.open(paths.label_path("2020", b)) as src:
        raw = src.read(1)  # 0 no mangrove, 1 both maps, 2 only GMW, 3 only WorldCover
    c = counted(b)
    area = np.array([(c & (rf == 1)).sum(), (c & (raw == 1)).sum(), (c & ((raw == 1) | (raw == 2))).sum(),
                     (c & ((raw == 1) | (raw == 3))).sum(), (c & (raw >= 1)).sum(), (c & (rf == NONE)).sum()])
    if row["split"] != "test":
        return area, None
    x, label = read(b)  # label 255 also where an input is missing, as in the map, and where the place is not counted
    maps = {"rf": rf, **{name: features(x, (name,))[0] >= t for name, t in baselines.items()}}  # NaN: no mangrove
    return area, {name: confusion(label, m) for name, m in maps.items()}


def season_tally(row):
    """Pixels of a block that can be compared (counted, with inputs and MIN_CLEAR clear dates in every season), its
    counted pixels, and the comparable pixels of each of SEASON_AREAS."""
    b = row["block_id"]
    comparable, maps = counted(b).copy(), []
    for s in SEASONS:
        with rasterio.open(paths.prediction_path(MODEL, s, b)) as src:
            rf = src.read(2)
        with rasterio.open(paths.composite_path(s, b)) as src:
            clear = src.read(src.descriptions.index("clear_dates") + 1)
        comparable &= (rf != NONE) & (clear >= MIN_CLEAR)
        maps.append(rf == 1)
    for layer in GMW_LAYERS:
        with rasterio.open(paths.label_path(layer, b)) as src:
            maps.append(src.read(1) == 1)
    return np.array([comparable.sum(), counted(b).sum(), *((m & comparable).sum() for m in maps)])


def interval(counts, pick):
    """95 % interval of the IoU of the sum of counts (blocks x 4) over the resamples pick (resamples x blocks)."""
    return np.nanpercentile(scores(counts[pick].sum(1))["iou"], [2.5, 97.5])


def grouped(blocks):
    """(region, zone, split, blocks) by zone and split, in the order of blocks.csv, then by region and in all."""
    groups = [*dict.fromkeys((r["region"], r["zone"], r["split"]) for r in blocks),
              *((region, "Total", "") for region in dict.fromkeys(r["region"] for r in blocks)), ("", "Total", "")]
    return [(region, zone, split, [r for r in blocks if region in (r["region"], "") and
                                   (zone == "Total" or (r["zone"], r["split"]) == (zone, split))])
            for region, zone, split in groups]


def area_rows(blocks, area):
    """rf_area_by_zone.csv rows: hectares of AREAS by group of grouped()."""
    rows = []
    for region, zone, split, members in grouped(blocks):
        ha = sum(area[r["block_id"]] for r in members) * PIXEL_HA
        rows.append({"region": region, "zone": zone, "split": split, "blocks": len(members),
                     **{f"{a}_ha": round(float(h)) for a, h in zip(AREAS, ha)}})
    return rows


def season_rows(blocks, tallies):
    """rf_area_by_season.csv rows: comparable share and hectares of SEASON_AREAS by group of grouped()."""
    rows = []
    for region, zone, split, members in grouped(blocks):
        t = sum(tallies[r["block_id"]] for r in members)
        rows.append({"region": region, "zone": zone, "split": split, "blocks": len(members),
                     "comparable_pct": round(100 * float(t[0] / t[1]), 1),
                     **{f"{a}_ha": round(float(h) * PIXEL_HA) for a, h in zip(SEASON_AREAS, t[2:])}})
    return rows


def mapped_with(model, season, blocks):
    """Whether every block has a map of the season made by the model."""
    for r in blocks:
        path = paths.prediction_path(MODEL, season, r["block_id"])
        if not path.exists():
            return False
        with rasterio.open(path) as src:
            if src.tags().get("model") != model:
                return False
    return True


def write(name, rows):
    """A table of reports/tables, with 4 decimals."""
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    model_path = paths.MODELS / "rf.joblib"
    if not model_path.exists():
        raise SystemExit("No models/rf.joblib: run scripts/rf_train.py and scripts/rf_predict.py first")
    bundle = joblib.load(model_path)
    this_model = model_id(model_path)
    blocks = load_blocks()
    if not mapped_with(this_model, SEASON, blocks):
        raise SystemExit(f"Some blocks have no {SEASON} map of the current models/rf.joblib: run "
                         "scripts/rf_predict.py first")
    test = [r for r in blocks if r["split"] == "test"]
    methods = ("rf", *bundle["baselines"])
    print(f"Random Forest test on {len(test)} blocks; areas over {len(blocks)} blocks", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(partial(tally, baselines=bundle["baselines"]), blocks, chunksize=4))
    area = {r["block_id"]: a for r, (a, _) in zip(blocks, results)}
    conf = {r["block_id"]: c for r, (_, c) in zip(blocks, results) if c is not None}

    groups = [("all", "", "test", test),
              *(("zone", region, zone, [r for r in test if r["zone"] == zone])
                for region, zone in dict.fromkeys((r["region"], r["zone"]) for r in test))]
    rng = np.random.default_rng(SEED)
    rows = []
    for group, region, name, members in groups:
        pick = rng.integers(0, len(members), (BOOTSTRAP, len(members)))
        for method in methods:
            counts = np.array([conf[r["block_id"]][method] for r in members])
            total = counts.sum(0)
            s = scores(total)
            low, high = interval(counts, pick)
            rows.append({"group": group, "region": region, "name": name, "blocks": len(members),
                         "pixels": int(total.sum()),
                         "mangrove_pct": round(100 * float(total[2] + total[3]) / total.sum(), 1), "method": method,
                         "iou": s["iou"], "iou_low": float(low), "iou_high": float(high),
                         **{k: v for k, v in s.items() if k != "iou"}})
        print(f"   {name} ({len(members)} blocks): IoU "
              + ", ".join(f"{r['method']} {r['iou']:.3f} ({r['iou_low']:.3f}-{r['iou_high']:.3f})"
                          for r in rows[-len(methods):]), flush=True)
    write("rf_test.csv", rows)
    write("rf_test_blocks.csv", [{"block_id": r["block_id"], "zone": r["zone"], "method": m,
                                  **dict(zip(("tn", "fp", "fn", "tp"), map(int, conf[r["block_id"]][m])))}
                                 for r in test for m in methods])

    by_zone = area_rows(blocks, area)
    write("rf_area_by_zone.csv", by_zone)
    in_test = [r for r in by_zone if r["split"] == "test"]
    print(f"   mangrove in the test zones: Random Forest {sum(r['rf_ha'] for r in in_test):,} ha, label "
          f"{sum(r['label_ha'] for r in in_test):,} ha, GMW {sum(r['gmw_ha'] for r in in_test):,} ha, WorldCover "
          f"{sum(r['worldcover_ha'] for r in in_test):,} ha")

    missing = [s for s in SEASONS if not mapped_with(this_model, s, blocks)]
    if missing:
        print(f"   no rf_area_by_season.csv: the current model has not mapped {', '.join(missing)} (run "
              f"scripts/rf_predict.py --season ...)")
        return
    with ProcessPoolExecutor(WORKERS) as pool:
        tallies = dict(zip((r["block_id"] for r in blocks), pool.map(season_tally, blocks, chunksize=4)))
    by_season = season_rows(blocks, tallies)
    write("rf_area_by_season.csv", by_season)
    for r in by_season:
        if r["zone"] == "Total" and r["region"]:
            print(f"   {r['region']} ({r['comparable_pct']} % comparable): Random Forest "
                  + ", ".join(f"{s} {r[f'rf_{s}_ha']:,}" for s in SEASONS) + " ha; GMW "
                  + ", ".join(f"{g[4:]} {r[f'{g}_ha']:,}" for g in GMW_LAYERS) + " ha")


if __name__ == "__main__":
    main()
