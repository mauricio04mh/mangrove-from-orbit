"""U-Net vs Random Forest: false positives by stratum, on test.

scripts/rf_train.py's rf_strata.csv shows where the Random Forest's false positives (mangrove it marks that is not
really mangrove) fall, on its val sample. This asks the same question of both models together, on the test blocks
(the ones neither model learnt from or was tuned on), over every pixel rather than a sample, so the two numbers are
not just "who has fewer false positives" but "do the two models make the same kind of mistake, or different ones":
if the U-Net's errors moved away from the Random Forest's, this says something about why it scores differently, not
only that it does.

The stratum of a labelled (not IGNORE) pixel, as scripts/rf_samples.py defines it:
  mangrove       label 1
  near_mangrove  label 0 within NEAR metres of a pixel that GMW or WorldCover calls mangrove: the edge where the two
                 maps disagree, and the channels, mud and ponds beside the mangrove
  vegetation     label 0 farther away, NDVI >= VEGETATION_NDVI: forest, swamp, crops
  other          label 0 farther away, lower NDVI: open water, bare ground, salt flats, towns

Writes reports/tables/unet_strata.csv: pixels of each stratum in the test blocks, the share each model maps as
mangrove there, and the share of each model's own false positives that stratum accounts for.

Run from the repository root after scripts/unet_predict.py and scripts/rf_predict.py (both without --season):
    python scripts/unet_strata.py
"""
import csv

import numpy as np
import rasterio
from scipy import ndimage

from mangrove import paths
from mangrove.dataset import SEASON, load_blocks, read
from mangrove.grid import RES
from mangrove.rf import features

MODELS = ("unet", "rf")
NEAR = 300  # metres, as scripts/rf_samples.py
VEGETATION_NDVI = 0.2
STRATA = ("mangrove", "near_mangrove", "vegetation", "other")
NONE = 255


def strata_of(block_id):
    """Stratum of every pixel of a block (uint8, NONE where the label is IGNORE), over the whole block rather than a
    sample, otherwise exactly as scripts/rf_samples.py's strata_of()."""
    x, y = read(block_id)
    with rasterio.open(paths.label_path("2020", block_id)) as src:
        mapped = src.read(1) >= 1  # 1 both maps, 2 only GMW, 3 only WorldCover
    near = (ndimage.distance_transform_edt(~mapped) * RES <= NEAR) if mapped.any() else np.zeros(y.shape, bool)
    vegetation = features(x, ("ndvi",))[0] >= VEGETATION_NDVI  # NaN is not vegetation
    strata = np.select([y == 1, (y == 0) & near, (y == 0) & vegetation, y == 0], [0, 1, 2, 3], NONE).astype("uint8")
    return strata


def main():
    test = [r for r in load_blocks() if r["split"] == "test"]
    print(f"Strata of the false positives on {len(test)} test blocks", flush=True)

    pixels = np.zeros(len(STRATA), np.int64)
    mapped_count = {m: np.zeros(len(STRATA), np.int64) for m in MODELS}
    for r in test:
        block_id = r["block_id"]
        strata = strata_of(block_id)
        for s in range(len(STRATA)):
            pixels[s] += int((strata == s).sum())
        for m in MODELS:
            with rasterio.open(paths.prediction_path(m, SEASON, block_id)) as src:
                pred = src.read(2) == 1
            for s in range(len(STRATA)):
                mapped_count[m][s] += int((pred & (strata == s)).sum())

    rows = []
    for m in MODELS:
        false_positives = mapped_count[m][1:].sum()  # strata 1, 2, 3 are label 0; stratum 0 is label 1, a hit
        for s, name in enumerate(STRATA):
            rows.append({"model": m, "stratum": name, "pixels": int(pixels[s]),
                         "mapped_as_mangrove": round(float(mapped_count[m][s] / max(pixels[s], 1)), 4),
                         "share_of_false_positives": round(
                             float((mapped_count[m][s] if s else 0) / max(false_positives, 1)), 4)})
        print(f"   {m}: " + ", ".join(f"{STRATA[s]} {100 * mapped_count[m][s] / max(pixels[s], 1):.1f} % mapped"
                                       for s in range(len(STRATA))), flush=True)
        print(f"      false positives by stratum: "
              + ", ".join(f"{STRATA[s]} {100 * mapped_count[m][s] / max(false_positives, 1):.1f} %"
                          for s in range(1, len(STRATA))), flush=True)

    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / "unet_strata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved reports/tables/unet_strata.csv ({sum(pixels):,} labelled pixels)")


if __name__ == "__main__":
    main()
