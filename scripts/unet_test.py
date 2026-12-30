"""U-Net vs Random Forest: paired comparison on test.

Scores the 2019-20 maps of scripts/unet_predict.py and scripts/rf_predict.py on the same test blocks and the same
labelled pixels, so the two models answer the one question stage 4 asks: does the U-Net beat the Random Forest.
Writes reports/tables/unet_vs_rf_test.csv (scores over every labelled pixel of the test blocks, all of them and each
test zone, for both models) and unet_vs_rf_blocks.csv (confusion of each test block and model, for a closer look).

Test is scored once, after both models, their thresholds and the Random Forest's majority filter were chosen; nothing
here goes back into them. Each place counts once (mangrove.dataset.counted), as scripts/rf_test.py does.

Run from the repository root after scripts/unet_predict.py and scripts/rf_predict.py (both without --season, so the
2019-20 maps of the current models exist):
    python scripts/unet_test.py
"""
import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import SEASON, load_blocks, read
from mangrove.metrics import confusion, scores

MODELS = ("unet", "rf")
SEED = 2020
BOOTSTRAP = 2000


def tally(block_id):
    """confusion(label, map) of each model on a test block, each place counted once. mangrove.dataset.read() gives
    the label 255 where the two label maps disagree, where an input is missing (as in each model's own map) and
    where the place is not counted (mangrove.dataset.counted), exactly as scripts/rf_test.py scores it."""
    label = read(block_id)[1]
    out = {}
    for model in MODELS:
        with rasterio.open(paths.prediction_path(model, SEASON, block_id)) as src:
            out[model] = confusion(label, src.read(2))
    return out


def mapped_with(model, blocks):
    for r in blocks:
        path = paths.prediction_path(model, SEASON, r["block_id"])
        if not path.exists():
            return False
    return True


def interval(counts, pick):
    """95 % interval of the IoU of the sum of counts (blocks x 4) over the resamples pick (resamples x blocks)."""
    return np.nanpercentile(scores(counts[pick].sum(1))["iou"], [2.5, 97.5])


def write(name, rows):
    import csv
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    blocks = load_blocks()
    for model in MODELS:
        if not mapped_with(model, blocks):
            raise SystemExit(f"Some blocks have no {SEASON} map by {model}: run scripts/{model}_predict.py first")
    test = [r for r in blocks if r["split"] == "test"]
    print(f"U-Net vs Random Forest on {len(test)} test blocks", flush=True)
    conf = {r["block_id"]: tally(r["block_id"]) for r in test}

    groups = [("all", "", "test", test),
              *(("zone", region, zone, [r for r in test if r["zone"] == zone])
                for region, zone in dict.fromkeys((r["region"], r["zone"]) for r in test))]
    rng = np.random.default_rng(SEED)
    rows, block_rows = [], []
    for group, region, name, members in groups:
        pick = rng.integers(0, len(members), (BOOTSTRAP, len(members)))
        for model in MODELS:
            counts = np.array([conf[r["block_id"]][model] for r in members])
            total = counts.sum(0)
            s = scores(total)
            low, high = interval(counts, pick)
            rows.append({"group": group, "region": region, "name": name, "blocks": len(members),
                         "pixels": int(total.sum()), "model": model, "iou": s["iou"], "iou_low": float(low),
                         "iou_high": float(high), **{k: v for k, v in s.items() if k != "iou"}})
        print(f"   {name} ({len(members)} blocks): IoU "
              + ", ".join(f"{r['model']} {r['iou']:.3f} ({r['iou_low']:.3f}-{r['iou_high']:.3f})"
                          for r in rows[-len(MODELS):]), flush=True)
    write("unet_vs_rf_test.csv", rows)

    for r in test:
        for model in MODELS:
            block_rows.append({"block_id": r["block_id"], "zone": r["zone"], "model": model,
                               **dict(zip(("tn", "fp", "fn", "tp"), map(int, conf[r["block_id"]][model])))})
    write("unet_vs_rf_blocks.csv", block_rows)

    all_rows = [r for r in rows if r["group"] == "all"]
    best = max(all_rows, key=lambda r: r["iou"])
    print(f"\nBest on test: {best['model']} (IoU {best['iou']:.3f} vs "
          + ", ".join(f"{r['model']} {r['iou']:.3f}" for r in all_rows if r is not best) + ")")


if __name__ == "__main__":
    main()
