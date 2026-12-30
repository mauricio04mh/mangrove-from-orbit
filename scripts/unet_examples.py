"""U-Net vs Random Forest: example maps.

A figure of a handful of test blocks, to look at the two models' maps next to the label and each other, the way a
table of scores alone cannot: reports/figures/unet_examples.png, one row per block --
  1. the composite in true colour (2019-20)
  2. the label (green mangrove, yellow "ignore": the two label maps disagree, or an input is missing)
  3. the Random Forest's map against the label (green hit, orange false positive, magenta false negative, grey
     where the label says "ignore")
  4. the U-Net's map, the same way

The blocks shown are the three with the most GMW 2020 mangrove of each test zone (BLOCKS_PER_ZONE), so the figure
covers both test zones without the clutter of all 13 blocks.

Run from the repository root after scripts/unet_predict.py and scripts/rf_predict.py (2019-20, no --season):
    python scripts/unet_examples.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import SEASON, BANDS, load_blocks, read

MODELS = ("rf", "unet")
BLOCKS_PER_ZONE = 3
DPI = 90


def rgb(x):
    """True-colour image (rows x cols x 3) from the reflectance x returns (bands x rows x cols, mangrove.dataset
    read()'s order, BANDS); stretched to the 2nd-98th percentile and clipped to [0, 1], NaN (no input) as black."""
    picture = np.dstack([x[BANDS.index(b)] for b in ("red", "green", "blue")])
    lo, hi = np.nanpercentile(picture, (2, 98))
    return np.nan_to_num(np.clip((picture - lo) / (hi - lo), 0, 1))


def label_panel(label):
    """green mangrove (1), yellow ignore (255), black no mangrove (0)."""
    out = np.zeros((*label.shape, 3))
    out[label == 1] = (0.1, 0.6, 0.2)
    out[label == 255] = (0.95, 0.75, 0.1)
    return out


def map_panel(mapped, label):
    """green hit, orange false positive, magenta false negative, grey where the label is "ignore"."""
    pred = mapped == 1
    out = np.zeros((*label.shape, 3))
    out[pred & (label == 1)] = (0.1, 0.6, 0.1)
    out[pred & (label == 0)] = (0.9, 0.5, 0.0)
    out[~pred & (label == 1)] = (0.8, 0.1, 0.8)
    out[label == 255] = (0.5, 0.5, 0.5)
    return out


def chosen_blocks(blocks):
    test = [r for r in blocks if r["split"] == "test"]
    by_zone = {}
    for r in test:
        by_zone.setdefault(r["zone"], []).append(r)
    out = []
    for zone, rows in by_zone.items():
        rows.sort(key=lambda r: -float(r["gmw_2020_ha"]))
        out += rows[:BLOCKS_PER_ZONE]
    return out


def main():
    blocks = chosen_blocks(load_blocks())
    cols = ["2019-20 composite", "etiqueta (amarillo = ignorar)", "Random Forest", "U-Net"]
    fig, axes = plt.subplots(len(blocks), len(cols), figsize=(4 * len(cols), 4 * len(blocks)))
    for row, r in zip(axes, blocks):
        block_id = r["block_id"]
        x, label = read(block_id)
        row[0].imshow(rgb(x))
        row[1].imshow(label_panel(label))
        for ax, model in zip(row[2:], MODELS):
            with rasterio.open(paths.prediction_path(model, SEASON, block_id)) as src:
                mapped = src.read(2)
            ax.imshow(map_panel(mapped, label))
        for ax, title in zip(row, (f"{block_id} ({r['zone']})", *cols[1:])):
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle("Etiqueta vs. Random Forest vs. U-Net, temporada 2019-20 (verde = acierto, naranja = falso "
                 "positivo, magenta = falso negativo)", fontsize=11, y=1.002)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    path = paths.FIGURES / "unet_examples.png"
    plt.savefig(path, dpi=DPI)
    print(f"Saved {path.relative_to(paths.ROOT)} ({len(blocks)} blocks, {path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
