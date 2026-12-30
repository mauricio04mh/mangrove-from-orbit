"""U-Net training.

Stage 4 of lineas-de-trabajo.pdf (version 4): a U-Net over the same inputs and label as the Random Forest
(scripts/rf_train.py), to see whether a deep model beats it. Trains on the 2019-20 composites and the 2020 label of
the 26 train blocks of data/processed/blocks.csv, and is tuned on the 8 val blocks; test is scored once, by
scripts/unet_test.py, after this and scripts/unet_predict.py.

Inputs: the features the Random Forest's own feature selection chose (mangrove.rf.FEATURES, the elevation and the
water distance, docs/random-forest.md) -- 17 in all, not the 19 of mangrove.rf.ALL_FEATURES (texture did not make the
cut). Unlike the Random Forest, which trains on a sample of pixels, this network needs the spatial layout of its
input: a crop, not a bag of pixels.

No patch catalogue. The team's Random Forest avoids a stage-3 patch catalogue -- it draws pixels straight out of the
blocks (scripts/rf_samples.py). This script follows the same idea for the U-Net: a block's 17 features fit in memory
(~70 MB each), so every train and val block is read and its features computed once, up front, and a training step
takes a random 256 x 256 crop out of a cached block instead of reading a parche written earlier to disk. Nothing
about patches is written; there is nothing to keep in sync if the inputs change.

Crops, not whole blocks, because of two limits a block alone would hit: a 1024 x 1024 input leaves very little room
in a batch (GPUs want several images at once for a stable gradient), and 26 blocks are very few examples for a model
with millions of parameters to learn from without memorising them. A 256 x 256 crop is a much lighter unit, and a
fresh random one is drawn every time, so the network never sees the exact same input twice.

Augmentation: a random flip and a random 90-degree rotation on every crop (a mangrove is still a mangrove turned
around), which stretches the few blocks we have into more effective variety.

Encoder: segmentation_models_pytorch's Unet with a ResNet-34 encoder pretrained on ImageNet (its first layer is
widened to the 17 input channels; the extra ones start at the weights' mean, like the usual trick for extra
channels). With only 26 blocks to learn from, starting from weights that already recognise edges and shapes general
to any image is far more promising than starting from nothing.

Loss: binary cross-entropy + Dice, over pixels whose label is not IGNORE (255: the two label maps disagree there, an
input is missing, or the pixel belongs to another block -- mangrove.dataset.read()). BCE is weighted for the class
imbalance (pos_weight, the ratio of no-mangrove to mangrove train pixels): without it, a first attempt at this script
pushed every probability very low by epoch 20 or so (the val threshold that best separated mangrove kept sliding down
to 0.01, a sign of a skewed, poorly calibrated probability rather than a real improvement; its test IoU, 0.54, was
far below the Random Forest's 0.73, even though the same probabilities at a higher threshold scored 0.87 -- the
network could tell mangrove from the rest, but no single global threshold chosen on val did it justice). Dice looks
directly at the overlap with the mangrove region, which is what IoU measures too.

Validation and model choice, in two stages, like scripts/rf_train.py's hyperparameters-then-threshold: after every
epoch, the current network maps each val block whole, in one pass (it is fully convolutional, so it takes an input
of any size -- no need to tile a block into windows and stitch the pieces, which a plain crop-by-crop map would need
to avoid seams at the edges), and is scored at a fixed threshold of 0.5; the epoch with the highest val IoU there is
kept (early stopping by hand: EPOCHS runs, the best one wins, so one run already tells us whether more epochs could
still help). Only once that epoch is chosen is its threshold swept over every value of THRESHOLDS and fixed at the
best one -- sweeping 99 thresholds at every one of 40 epochs and keeping the single highest IoU over all of it, which
a first version of this script did, exposes val to about 4,000 correlated candidates; nearly any run turns up one
that fits val's own noise, usually an extreme threshold on a middling epoch, not a real improvement (that version's
test IoU, 0.54 against the Random Forest's 0.73, came from exactly that: a threshold of 0.01 that does not travel,
chosen by an epoch whose probabilities happened to suit it. mangrove.rf's forest does not have this exposure: it is
fit once, as a whole, and its threshold is swept once, on that one finished model).

Run from the repository root after scripts/dem.py (elevation) and scripts/composites.py 2019-20, scripts/labels.py:
    python scripts/unet_train.py
Writes models/unet.pt (not in git) and reports/tables/unet_history.csv (loss and val IoU of every epoch) and
unet_threshold.csv (val scores of the final network at every threshold).
"""
import argparse
import csv
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mangrove import paths
from mangrove.dataset import SEASON, load_blocks, read
from mangrove.grid import BLOCK
from mangrove.metrics import scores, sweep
from mangrove.rf import FEATURES, block_features

INPUT_FEATURES = FEATURES + ("elevation", "water_distance")  # the Random Forest's chosen set (docs/random-forest.md)
SEED = 2020
CROP = 256
EPOCHS = 40
STEPS_PER_EPOCH = 300  # crops per epoch; batches x batch size covers the 26 train blocks several times over
BATCH = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
WORKERS = 4
THRESHOLDS = np.arange(1, 100) / 100
IGNORE = 255
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_block(block_id):
    """17 input features (float32, IGNORE x 1024 x 1024, NaN where missing) and the 2020 label (uint8) of a block."""
    x = block_features(block_id, SEASON, INPUT_FEATURES)
    y = read(block_id, SEASON, "2020")[1]
    return x, y


def normalizer(cache, train_ids):
    """Mean and standard deviation of each feature over every pixel of the train blocks."""
    stacked = np.concatenate([cache[b][0].reshape(len(INPUT_FEATURES), -1) for b in train_ids], axis=1)
    mean = np.nanmean(stacked, axis=1).astype("float32")
    std = (np.nanstd(stacked, axis=1) + 1e-6).astype("float32")
    return mean, std


def normalize(x, mean, std):
    """x (features x rows x cols), normalized and with NaN (missing input) set to 0, the mean after normalizing."""
    return np.nan_to_num((x - mean[:, None, None]) / std[:, None, None]).astype("float32")


class Crops(Dataset):
    """STEPS_PER_EPOCH random crops of CROP x CROP pixels from the train blocks, each a fresh draw: this "epoch" is
    not a pass over fixed examples, just how often the network is scored and checkpointed."""

    def __init__(self, cache, ids, mean, std, seed):
        self.cache, self.ids, self.mean, self.std = cache, list(ids), mean, std
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return STEPS_PER_EPOCH

    def __getitem__(self, _):
        for _ in range(20):  # redraw a crop with no labelled pixel at all; near-certain to succeed well before 20
            block_id = self.ids[self.rng.integers(len(self.ids))]
            x, y = self.cache[block_id]
            r, c = self.rng.integers(BLOCK - CROP + 1, size=2)
            yc = y[r:r + CROP, c:c + CROP]
            if (yc != IGNORE).any():
                break
        xc = normalize(x[:, r:r + CROP, c:c + CROP], self.mean, self.std)
        k = self.rng.integers(4)
        xc, yc = np.rot90(xc, k, (1, 2)), np.rot90(yc, k)
        if self.rng.random() < 0.5:
            xc, yc = xc[:, :, ::-1], yc[:, ::-1]
        if self.rng.random() < 0.5:
            xc, yc = xc[:, ::-1, :], yc[::-1, :]
        return torch.from_numpy(xc.copy()), torch.from_numpy(yc.copy().astype("int64"))


def loss_fn(logits, y, pos_weight):
    """BCE (weighted for the class imbalance, as the pixels without mangrove are the large majority) + Dice of the
    logits (batch x 1 x rows x cols) against y (batch x rows x cols, IGNORE excluded)."""
    mask = y != IGNORE
    if not mask.any():
        return logits.sum() * 0
    lg, t = logits[:, 0][mask], y[mask].float()
    bce = F.binary_cross_entropy_with_logits(lg, t, pos_weight=pos_weight)
    p = torch.sigmoid(lg)
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice


@torch.no_grad()
def predict_block(model, x, mean, std):
    """Mangrove probability of a whole block (rows x cols), one forward pass, no cropping."""
    model.eval()
    xn = torch.from_numpy(normalize(x, mean, std)[None]).to(DEVICE)
    return torch.sigmoid(model(xn))[0, 0].cpu().numpy()


def val_confusion(model, val_cache, mean, std, thresholds):
    """Confusion of every threshold over every val block, summed."""
    counts = np.zeros((len(thresholds), 4), np.int64)
    for x, y in val_cache.values():
        prob = predict_block(model, x, mean, std)
        counts += sweep(y, prob, thresholds)
    return counts


def checkpoint_iou(model, val_cache, mean, std):
    """Val IoU at a fixed threshold (0.5), to pick the best epoch to keep: sweeping every threshold at every epoch,
    as a first version of this script did, exposes val to 40 x 99 correlated candidates and all but guarantees one
    of them is a false, noisy optimum -- usually an extreme threshold that happened to fit one epoch's probabilities,
    not a real improvement (reports/tables/unet_history.csv of that version keeps sliding to a threshold near 0,
    a sign of this, visible before ever scoring test). The final threshold is swept once, after training, on the one
    epoch this chooses -- as scripts/rf_train.py sweeps it once, on its one final, already-chosen forest."""
    return scores(val_confusion(model, val_cache, mean, std, (0.5,))[0])["iou"]


def best_threshold(model, val_cache, mean, std):
    """The threshold of THRESHOLDS with the highest val IoU, its scores, and the confusion at every threshold."""
    counts = val_confusion(model, val_cache, mean, std, THRESHOLDS)
    k = int(np.nanargmax(scores(counts)["iou"]))
    return float(THRESHOLDS[k]), scores(counts[k]), counts


def write_table(name, rows):
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def save(path, obj):
    """A file written under another name first, so that an interrupted run leaves no partial file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    torch.save(obj, part)
    part.replace(path)


def train_model(cache, train_ids, val_ids, mean, std, epochs, quiet=False):
    """Trains one U-Net on train_ids, checkpointing the epoch with the highest val IoU at a fixed threshold of 0.5
    (checkpoint_iou). Returns the per-epoch history, the best epoch, its pretrained flag and its state dict -- the
    one piece every caller needs, scripts/unet_train.py's main() and scripts/unet_cv.py's folds alike."""
    val_cache = {b: cache[b] for b in val_ids}
    train_labels = np.concatenate([cache[b][1].ravel() for b in train_ids])
    labelled = train_labels[train_labels != IGNORE]
    pos_weight = torch.tensor(float((labelled == 0).sum() / max((labelled == 1).sum(), 1)), device=DEVICE)
    if not quiet:
        print(f"   {labelled.mean():.1%} mangrove of the labelled train pixels; pos_weight {pos_weight:.2f}",
              flush=True)

    loader = DataLoader(Crops(cache, train_ids, mean, std, SEED), batch_size=BATCH, shuffle=False,
                        num_workers=WORKERS, persistent_workers=WORKERS > 0)

    try:
        model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=len(INPUT_FEATURES), classes=1)
        pretrained = "imagenet"
    except Exception as e:  # no network: train the encoder from scratch rather than fail
        print(f"Could not download the ImageNet weights ({e}); training the encoder from scratch")
        model = smp.Unet("resnet34", encoder_weights=None, in_channels=len(INPUT_FEATURES), classes=1)
        pretrained = "none"
    model.to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * len(loader))
    if not quiet:
        print(f"   Device {DEVICE}, pretrained {pretrained}, {epochs} epochs x {len(loader)} steps of {BATCH} crops",
              flush=True)

    history, best = [], (-1.0, None, None)
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = loss_fn(model(x), y, pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item()
        iou_at_half = checkpoint_iou(model, val_cache, mean, std)
        history.append({"epoch": epoch, "loss_train": total_loss / len(loader), "iou_val_at_0.5": iou_at_half,
                        "seconds": time.time() - t0})
        if iou_at_half > best[0]:
            best = (iou_at_half, epoch, {k: v.cpu().clone() for k, v in model.state_dict().items()})
        if not quiet:
            print(f"   epoch {epoch:2d}  loss {total_loss / len(loader):.4f}  IoU val at 0.5 {iou_at_half:.4f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return history, best, pretrained


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    blocks = load_blocks()
    train_ids = [r["block_id"] for r in blocks if r["split"] == "train"]
    val_ids = [r["block_id"] for r in blocks if r["split"] == "val"]

    print(f"Loading {len(train_ids)} train and {len(val_ids)} val blocks ({len(INPUT_FEATURES)} features each)",
          flush=True)
    t0 = time.time()
    cache = {b: load_block(b) for b in train_ids + val_ids}
    print(f"   done in {time.time() - t0:.0f} s", flush=True)
    mean, std = normalizer(cache, train_ids)
    val_cache = {b: cache[b] for b in val_ids}

    history, (best_iou, best_epoch, best_state), pretrained = train_model(cache, train_ids, val_ids, mean, std,
                                                                          args.epochs)
    write_table("unet_history.csv", history)

    model = smp.Unet("resnet34", encoder_weights=None, in_channels=len(INPUT_FEATURES), classes=1)
    model.load_state_dict(best_state)
    model.to(DEVICE)
    threshold, val_scores, counts = best_threshold(model, val_cache, mean, std)
    write_table("unet_threshold.csv", [{"threshold": float(t), **{k: float(v[i]) for k, v in scores(counts).items()}}
                                       for i, t in enumerate(THRESHOLDS)])
    print(f"Best epoch {best_epoch}/{args.epochs}: threshold {threshold:.2f}, val IoU {val_scores['iou']:.4f}, "
          f"precision {val_scores['precision']:.4f}, recall {val_scores['recall']:.4f}")

    save(paths.MODELS / "unet.pt", {
        "model_state": best_state, "features": INPUT_FEATURES, "mean": mean, "std": std, "threshold": threshold,
        "epoch": best_epoch, "epochs": args.epochs, "pretrained": pretrained, "val": val_scores, "seed": SEED})
    print(f"Saved models/unet.pt ({(paths.MODELS / 'unet.pt').stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
