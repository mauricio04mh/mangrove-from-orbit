"""Patches.

Cuts each block with model inputs (mangrove.dataset.input_blocks: core70 and test; --all: every
block) into 16 patches of 256 x 256 pixels (2.56 km a side) and writes
data/processed/patches/patches.csv, one row per patch: its block and upper-left pixel in it (row,
col), the block's split, zone and core70 flag, a type, and the share of the patch that is usable,
mangrove, ignored, water... Nothing is copied: mangrove.dataset.read_patch() reads a patch from the
block layers.

Types, counting only the pixels that count in the block and have all their inputs:
  mangrove        label 1 in >= 1 % of the patch
  doubtful        some map sees mangrove in >= 1 % of the patch, but label 1 covers < 1 %
  hard_negative   no map sees mangrove, and >= 20 % is tree cover, cropland or herbaceous wetland
                  (ESA WorldCover 2020 classes 10, 40 and 90), which a model can mistake for mangrove
  coast_negative  no map sees mangrove, with >= 10 % water and >= 10 % land
  other           the rest: open water, towns, bare ground, a few pixels of possible mangrove...
Patches without any usable pixel are left out.

Also writes reports/tables/patches_by_split.csv, and reports/tables/band_stats.csv with the mean and
standard deviation of each band over the usable pixels of the train blocks, to normalise the inputs.
Run after scripts/esa_composites.py, with --all if it ran with --all:
    python scripts/patches.py
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio
from rasterio.enums import Resampling

from mangrove import paths
from mangrove.dataset import BANDS, PATCH, input_blocks, read
from mangrove.grid import BLOCK, read_on_block

MIN_SHARE = 0.01  # of a patch, for the mangrove and doubtful types
CONFUSABLE = (10, 40, 90)  # WorldCover tree cover, cropland, herbaceous wetland
WATER = 80
TYPES = ("mangrove", "doubtful", "hard_negative", "coast_negative", "other")
SPLITS = ("train", "val", "test", "buffer")
PIXEL_HA = 0.01
WORKERS = min(8, os.cpu_count() or 1)


def worldcover_on_block(block):
    """ESA WorldCover 2020 class of each pixel of a block (0 where there is no tile)."""
    w, s, e, n = block.lonlat_bounds()
    out = np.zeros((BLOCK, BLOCK), "uint8")
    for path in sorted((paths.RAW / "worldcover").glob("*_Map.tif")):
        with rasterio.open(path) as src:
            left, bottom, right, top = src.bounds
        if left < e and right > w and bottom < n and top > s:
            out = np.maximum(out, read_on_block(path, block, Resampling.nearest))
    return out


def patches_of(row):
    """Rows of patches.csv for one row of blocks.csv, and the number of usable pixels with the sum and
    sum of squares of each band over them."""
    block = row["block"]
    x, label = read(block.id)
    with rasterio.open(paths.label_path("votes_2020", block.id)) as src:
        votes = src.read(1)
    cover = worldcover_on_block(block)
    usable = (votes != 255) & ~np.isnan(x).any(0)
    out = []
    for r in range(0, BLOCK, PATCH):
        for c in range(0, BLOCK, PATCH):
            win = np.s_[r:r + PATCH, c:c + PATCH]
            u = usable[win]
            if not u.any():
                continue

            def share(mask):
                return float((u & mask).sum()) / PATCH ** 2

            v, y, wc = votes[win], label[win], cover[win]
            f = {"usable": share(True), "mangrove": share(y == 1), "ignore": share(y == 255),
                 "any_map": share(v > 0), "water": share(wc == WATER), "land": share((wc != WATER) & (wc != 0)),
                 "confusable": share(np.isin(wc, CONFUSABLE))}
            if f["mangrove"] >= MIN_SHARE:
                kind = "mangrove"
            elif f["any_map"] >= MIN_SHARE:
                kind = "doubtful"
            elif f["any_map"] == 0 and f["confusable"] >= 0.2:
                kind = "hard_negative"
            elif f["any_map"] == 0 and f["water"] >= 0.1 and f["land"] >= 0.1:
                kind = "coast_negative"
            else:
                kind = "other"
            out.append({"patch_id": f"{block.id}_p{r // PATCH}{c // PATCH}", "block_id": block.id, "row": r,
                        "col": c, "split": row["split"], "zone": row["zone"], "core70": row["core70"], "type": kind,
                        **{f"{k}_frac": f"{v:.6f}" for k, v in f.items()}})
    values = x[:, usable].astype("float64")
    return out, (int(usable.sum()), values.sum(1), (values ** 2).sum(1))


def mangrove_pixels(patch):
    """Label-1 pixels of a patch (exact: its share has 6 decimals)."""
    return round(float(patch["mangrove_frac"]) * PATCH ** 2)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    blocks = input_blocks("--all" in sys.argv[1:])
    print(f"Patches of {len(blocks)} blocks", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(patches_of, blocks, chunksize=4))
    rows = [p for patches, _ in results for p in patches]
    write_csv(paths.PATCHES / "patches.csv", rows)

    table = []
    for split in (*SPLITS, "Total"):
        sel = [p for p in rows if split in (p["split"], "Total")]
        table.append({"split": split, "blocks": len({p["block_id"] for p in sel}), "patches": len(sel),
                      **{t: sum(p["type"] == t for p in sel) for t in TYPES},
                      "mangrove_ha": round(sum(mangrove_pixels(p) for p in sel) * PIXEL_HA)})
    write_csv(paths.TABLES / "patches_by_split.csv", table)
    for t in table:
        print("   " + "  ".join(f"{k} {v}" for k, v in t.items()))

    train = [moments for (_, moments), b in zip(results, blocks) if b["split"] == "train"]
    n = sum(m[0] for m in train)
    mean = sum(m[1] for m in train) / n
    std = np.sqrt(sum(m[2] for m in train) / n - mean ** 2)
    write_csv(paths.TABLES / "band_stats.csv",
              [{"band": b, "mean": f"{mean[k]:.4f}", "std": f"{std[k]:.4f}"} for k, b in enumerate(BANDS)])
    print(f"Band statistics over {n:,} train pixels: " + ", ".join(f"{b} {mean[k]:.3f}±{std[k]:.3f}"
                                                                    for k, b in enumerate(BANDS)))


if __name__ == "__main__":
    main()
