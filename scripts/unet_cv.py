"""U-Net: spatial cross-validation over the train zones, as a check on scripts/unet_train.py's single split.

scripts/rf_train.py chooses the Random Forest's hyperparameters and features with a 4-zone cross-validation (each
train zone scored once, left out of its own training): nearby pixels look alike, so a model scored on the zone it
learnt from looks better than it really is on ground it has never seen, and a single split could just be a lucky (or
unlucky) one. scripts/unet_train.py uses a single split instead (26 train blocks, the 8 of one zone for val), because
there is no hyperparameter grid to choose from here, only one architecture: this script checks whether that single
split's result was a fair one, by training with the exact same recipe on three more splits, each leaving out one of
the three train zones in turn (the val zone's own split is scripts/unet_train.py's run, included below for the same
comparison). Nothing here changes models/unet.pt or its tables: this is a check, not a new model to ship.

Each fold reuses the same 34 blocks' cached features (scripts/unet_train.py's load_block, computed once for all of
them), with only the train/val assignment changing by fold; the normalization (mean, std) is recomputed from each
fold's own train blocks, as it must be to not leak the held-out zone into it.

Run from the repository root after scripts/unet_train.py (so models/unet.pt's own val fold is already known) --
takes about as long as four runs of scripts/unet_train.py (~30-40 minutes on an Apple M5):
    python scripts/unet_cv.py
Writes reports/tables/unet_cv.csv.
"""
import argparse
import time

import segmentation_models_pytorch as smp
import torch

from mangrove.dataset import load_blocks
from unet_train import (DEVICE, EPOCHS, INPUT_FEATURES, best_threshold, load_block, normalizer, train_model,
                        write_table)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    epochs = parser.parse_args().epochs

    blocks = load_blocks()
    train_zones = sorted({r["zone"] for r in blocks if r["split"] == "train"})
    val_zone = next(r["zone"] for r in blocks if r["split"] == "val")
    by_zone = {zone: [r["block_id"] for r in blocks if r["zone"] == zone] for zone in (*train_zones, val_zone)}
    all_ids = [b for zone in (*train_zones, val_zone) for b in by_zone[zone]]

    print(f"Loading the {len(all_ids)} blocks of the {len(train_zones)} train zones and val ({len(INPUT_FEATURES)} "
          f"features each)", flush=True)
    t0 = time.time()
    cache = {b: load_block(b) for b in all_ids}
    print(f"   done in {time.time() - t0:.0f} s", flush=True)

    folds = [(zone, [b for z in train_zones if z != zone for b in by_zone[z]], by_zone[zone]) for zone in train_zones]
    folds.append((val_zone, [b for z in train_zones for b in by_zone[z]], by_zone[val_zone]))

    rows = []
    for i, (zone, train_ids, val_ids) in enumerate(folds, 1):
        print(f"\n{i}/{len(folds)} Held out: {zone} ({len(val_ids)} blocks, {len(train_ids)} train)", flush=True)
        torch.manual_seed(2020)
        mean, std = normalizer(cache, train_ids)
        t0 = time.time()
        history, (best_iou, best_epoch, best_state), pretrained = train_model(cache, train_ids, val_ids, mean, std,
                                                                               epochs, quiet=True)
        model = smp.Unet("resnet34", encoder_weights=None, in_channels=len(INPUT_FEATURES), classes=1)
        model.load_state_dict(best_state)
        model.to(DEVICE)
        val_cache = {b: cache[b] for b in val_ids}
        threshold, val_scores, _ = best_threshold(model, val_cache, mean, std)
        rows.append({"zone": zone, "blocks": len(val_ids), "train_blocks": len(train_ids), "best_epoch": best_epoch,
                     "threshold": threshold, **val_scores})
        print(f"   best epoch {best_epoch}/{epochs}, threshold {threshold:.2f}: IoU {val_scores['iou']:.4f}, "
              f"precision {val_scores['precision']:.4f}, recall {val_scores['recall']:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)

    write_table("unet_cv.csv", rows)
    ious = [r["iou"] for r in rows]
    print(f"\nIoU by zone left out: " + ", ".join(f"{r['zone']} {r['iou']:.3f}" for r in rows))
    print(f"mean {sum(ious) / len(ious):.3f}, range {min(ious):.3f}-{max(ious):.3f}")


if __name__ == "__main__":
    main()
