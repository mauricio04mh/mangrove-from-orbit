"""Random Forest maps.

Maps mangrove with the Random Forest of scripts/rf_train.py (models/rf.joblib) over the 49 blocks of blocks.csv, from
the composite of a season (2019-20 unless --season says otherwise), and writes
data/processed/predictions/rf/<season>/<block>.tif, on the block's grid, with two uint8 bands:
  1  probability of mangrove in whole percent, 0 to 100: how many of the thresholds 0.01, 0.02 ... 1 it reaches, so
     that band 1 >= k exactly where the probability is >= k / 100, as rf_train.py compared it
  2  the map: 1 mangrove, 0 no mangrove; band 1 against the threshold chosen on val, then the 3 x 3 majority filter
     if it helps on val
Both are 255 where a band of the composite is missing. Every pixel with inputs is mapped, also those that count in
another block (mangrove.dataset.counted): an area must leave them out, as scripts/rf_test.py does.

Majority filter. A per-pixel classifier leaves isolated pixels ("salt and pepper"). The filter makes each pixel what
most of the pixels with inputs in its 3 x 3 window are (itself included; a tie keeps it). It is kept if it raises the
IoU over every labelled pixel of the val blocks in 2019-20, the season of the labels, whatever season is mapped;
reports/tables/rf_filter.csv has those val scores with and without it. They should be close to the scores on the
val sample of rf_train.py, a million pixels of the same blocks.

Each file records in its tags the model it comes from (the start of the sha256 of models/rf.joblib), the season, the
threshold and whether the filter was applied. A run skips the blocks whose file matches them, so it resumes after an
interruption and maps again the blocks of an older model. The val blocks of 2019-20 are predicted in every run, to
decide on the filter.

The features of another season come from its own composite, except the elevation, which is the same map in every
season (mangrove.rf). In 2017-18 some blocks had few clear dates: docs/composites.md advises leaving out the pixels
with fewer than 2 (band 7 of the composite) before comparing seasons.

Run from the repository root after scripts/rf_train.py:
    python scripts/rf_predict.py [--season 2024-25]
"""
import argparse
import csv
import time

import joblib
import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import SEASON, SEASONS, load_blocks, read
from mangrove.grid import BLOCK
from mangrove.metrics import confusion, scores
from mangrove.rf import block_features, mangrove_probability, model_id

MODEL = "rf"
NONE = 255
STEPS = np.arange(1, 101) / 100  # the thresholds of rf_train.py (0.01 to 0.99, computed alike) and 1


def probability(model, names, block_id, season):
    """Band 1 of a block for a season."""
    valid = ~np.isnan(read(block_id, season)[0]).any(0)
    out = np.full(valid.shape, NONE, "uint8")
    if valid.any():
        f = block_features(block_id, season, names)
        prob = mangrove_probability(model, np.ascontiguousarray(f[:, valid].T))
        out[valid] = np.searchsorted(STEPS, prob, side="right")
    return out


def majority(mangrove, valid):
    """3 x 3 majority filter of a bool map, counting only the pixels with inputs; a tie keeps the pixel."""
    h, w = mangrove.shape
    ones, n = (sum(np.pad(a, 1)[i:i + h, j:j + w].astype("uint8") for i in range(3) for j in range(3))
               for a in (mangrove & valid, valid))
    return np.where(2 * ones == n, mangrove, 2 * ones > n) & valid


def mapped(prob, k, smooth):
    """Band 2 from band 1: mangrove where band 1 >= k, then the majority filter if smooth."""
    valid = prob != NONE
    mangrove = valid & (prob >= k)
    if smooth:
        mangrove = majority(mangrove, valid)
    return np.where(valid, mangrove, NONE).astype("uint8")


def is_done(path, tags):
    """Whether a block's file exists and comes from this model, season, threshold and filter."""
    if not path.exists():
        return False
    with rasterio.open(path) as src:
        found = src.tags()
    return all(found.get(key) == value for key, value in tags.items())


def write(path, prob, block, tags, k, smooth):
    """Two-band GeoTIFF of a block, written under another name first so that an interrupted run leaves no partial
    file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with rasterio.open(part, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=2, dtype="uint8", crs=block.crs,
                       transform=block.transform(), nodata=NONE, compress="deflate", tiled=True, blockxsize=256,
                       blockysize=256) as dst:
        dst.write(np.stack([prob, mapped(prob, k, smooth)]))
        dst.set_band_description(1, "mangrove probability, % (0-100); 255 no input")
        dst.set_band_description(2, f"1 mangrove (probability >= {k} %{', 3 x 3 majority' if smooth else ''}), "
                                    "0 no mangrove, 255 no input")
        dst.update_tags(**tags)
    part.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Random Forest maps of the blocks")
    parser.add_argument("--season", choices=SEASONS, default=SEASON)
    season = parser.parse_args().season
    model_path = paths.MODELS / "rf.joblib"
    if not model_path.exists():
        raise SystemExit("No models/rf.joblib: run scripts/rf_train.py first")
    bundle = joblib.load(model_path)
    model, names, threshold = bundle["model"], bundle["features"], bundle["threshold"]
    k = round(threshold * 100)
    if not 1 <= k <= 100 or STEPS[k - 1] != threshold:
        raise SystemExit(f"The threshold of models/rf.joblib, {threshold}, is not one of 0.01, 0.02 ... 1")
    blocks = load_blocks()
    for s in {SEASON, season}:
        missing = [r["block_id"] for r in blocks if not paths.composite_path(s, r["block_id"]).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} blocks have no composite of {s} ({', '.join(missing[:3])}...): run "
                             f"scripts/composites.py {s} first")
    this_model = model_id(model_path)
    print(f"Random Forest maps of {len(blocks)} blocks, {season} (model {this_model}, threshold {threshold:.2f}, "
          f"{len(names)} features)", flush=True)
    start = time.perf_counter()

    val = [r for r in blocks if r["split"] == "val"]
    probs, counts = {}, np.zeros((2, 4), np.int64)
    for r in val:
        label = read(r["block_id"])[1]
        probs[r["block_id"]] = probability(model, names, r["block_id"], SEASON)
        for i, smooth in enumerate((False, True)):
            counts[i] += confusion(label, mapped(probs[r["block_id"]], k, smooth))
    plain, smoothed = scores(counts[0]), scores(counts[1])
    smooth = smoothed["iou"] > plain["iou"]
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / "rf_filter.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filter", "pixels", *plain, "kept"])
        w.writeheader()
        for name, s, kept in (("none", plain, not smooth), ("majority_3x3", smoothed, smooth)):
            w.writerow({"filter": name, "pixels": int(counts[0].sum()), **{m: round(v, 4) for m, v in s.items()},
                        "kept": int(kept)})
    print(f"   {len(val)} val blocks of {SEASON}, {counts[0].sum():,} labelled pixels: IoU {plain['iou']:.4f} without "
          f"the majority filter, {smoothed['iou']:.4f} with it (val sample: {bundle['val']['iou']:.4f}); filter "
          f"{'kept' if smooth else 'left out'}", flush=True)
    if season != SEASON:
        probs = {}

    tags = {"model": this_model, "season": season, "threshold": str(threshold), "majority_filter": str(int(smooth))}
    kept, step = 0, max(1, len(blocks) // 10)
    for i, r in enumerate(blocks, 1):
        path = paths.prediction_path(MODEL, season, r["block_id"])
        if is_done(path, tags):
            kept += 1
        else:
            prob = probs.pop(r["block_id"], None)
            if prob is None:
                prob = probability(model, names, r["block_id"], season)
            write(path, prob, r["block"], tags, k, smooth)
        if i % step == 0 or i == len(blocks):
            print(f"   blocks {i}/{len(blocks)} ({time.perf_counter() - start:.0f} s)", flush=True)
    size = sum(paths.prediction_path(MODEL, season, r["block_id"]).stat().st_size for r in blocks)
    print(f"Done: {len(blocks) - kept} blocks mapped, {kept} already done; {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
