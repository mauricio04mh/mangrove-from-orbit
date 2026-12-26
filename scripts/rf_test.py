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

Each place counts once: the pixels that count in another block (mangrove.dataset.counted) are left out of the areas,
and out of the scores, where their label is 255. Only the test zones compare the map with the label on ground the
model never saw; in train and val the areas show how far the map is from the label where it learnt or was tuned.

Interval. Neighbouring pixels are alike, so they are not independent draws: the interval comes from resampling the
blocks of the group, BOOTSTRAP times, the same resamples for every method. With few blocks, as the 3 of Jardines del
Rey, it is rough.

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
from mangrove.dataset import SEASON, counted, load_blocks, read
from mangrove.metrics import confusion, scores
from mangrove.rf import features, model_id

MODEL = "rf"
NONE = 255  # no input
PIXEL_HA = 0.01
AREAS = ("rf", "label", "gmw", "worldcover", "any_map", "no_input")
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


def interval(counts, pick):
    """95 % interval of the IoU of the sum of counts (blocks x 4) over the resamples pick (resamples x blocks)."""
    return np.nanpercentile(scores(counts[pick].sum(1))["iou"], [2.5, 97.5])


def area_rows(blocks, area):
    """Hectares of AREAS by zone and split, in the order of blocks.csv, then by region and in all."""
    groups = [*dict.fromkeys((r["region"], r["zone"], r["split"]) for r in blocks),
              *((region, "Total", "") for region in dict.fromkeys(r["region"] for r in blocks)), ("", "Total", "")]
    rows = []
    for region, zone, split in groups:
        members = [r for r in blocks if region in (r["region"], "") and (zone == "Total" or (r["zone"], r["split"])
                                                                         == (zone, split))]
        ha = sum(area[r["block_id"]] for r in members) * PIXEL_HA
        rows.append({"region": region, "zone": zone, "split": split, "blocks": len(members),
                     **{f"{a}_ha": round(float(h)) for a, h in zip(AREAS, ha)}})
    return rows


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
    stale = []
    for r in blocks:
        path = paths.prediction_path(MODEL, SEASON, r["block_id"])
        if not path.exists():
            stale.append(r["block_id"])
            continue
        with rasterio.open(path) as src:
            if src.tags().get("model") != this_model:
                stale.append(r["block_id"])
    if stale:
        raise SystemExit(f"{len(stale)} blocks have no {SEASON} map of the current models/rf.joblib "
                         f"({', '.join(stale[:3])}...): run scripts/rf_predict.py first")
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


if __name__ == "__main__":
    main()
