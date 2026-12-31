"""U-Net maps.

Maps mangrove with the U-Net of scripts/unet_train.py (models/unet.pt) over the 49 blocks of blocks.csv, from the
composite of a season (2019-20 unless --season says otherwise), and writes
data/processed/predictions/unet/<season>/<block>.tif, on the block's grid, with the same two uint8 bands as
scripts/rf_predict.py's files, so the two models' maps compare directly, block for block:
  1  probability of mangrove in whole percent, 0 to 100 (255 where an input of the block is missing), calibrated
     when models/unet.pt holds a calibration (scripts/unet_calibrate.py): sigmoid(a z + b) of the network's logit z,
     computed in full precision before rounding
  2  the map: 1 mangrove, 0 no mangrove, the network's own probability (in whole percent) against the threshold
     chosen on val; the calibration is monotone, so it does not change the map. No majority filter: the Random
     Forest's own needed one to clean up single-pixel noise; a network that already looks at a neighbourhood when it
     decides rarely leaves that kind of speckle

A block is one input to the network, one pass, no tiling into windows: the U-Net is fully convolutional, so a block
of any size maps in one go and there is no seam to stitch.

Each file records in its tags the model (the start of the sha256 of models/unet.pt), the season, the threshold,
and with a calibration its a and b and the threshold on the calibrated scale (threshold_calibrated), and a run skips the blocks whose file already matches them, so it resumes after an interruption and maps again the
blocks of a newer model.

Run from the repository root after scripts/unet_train.py (and scripts/unet_calibrate.py):
    python scripts/unet_predict.py [--season 2024-25]
"""
import argparse
import csv
import hashlib
import time

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from scipy.special import expit

from mangrove import paths
from mangrove.dataset import SEASON, SEASONS, load_blocks, read
from mangrove.grid import BLOCK
from mangrove.metrics import confusion, scores
from mangrove.rf import block_features

MODEL = "unet"
NONE = 255
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def model_id(path):
    """First 16 hex digits of the sha256 of a model file, as mangrove.rf.model_id does for the Random Forest."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_model(bundle):
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=len(bundle["features"]), classes=1)
    net.load_state_dict(bundle["model_state"])
    net.to(DEVICE).eval()
    return net


@torch.no_grad()
def logits(net, names, mean, std, block_id, season):
    """(z, p, valid): the network's logit and probability of every pixel of a block for a season (float32; p as the
    maps have always been made, sigmoid on the device, so band 2 stays byte for byte) and where they hold. valid is
    the composite's own coverage (mangrove.dataset.read(), the same criterion the label uses), not block_features'
    own NaN: a spatial feature such as elevation can be NaN on a DEM gap where the composite is fine; the network
    gets that as 0, the way the Random Forest's trees send a NaN down whichever branch suits them."""
    valid = ~np.isnan(read(block_id, season)[0]).any(0)
    z, p = np.zeros(valid.shape, "float32"), np.zeros(valid.shape, "float32")
    if valid.any():
        x = block_features(block_id, season, names)
        xn = np.nan_to_num((x - mean[:, None, None]) / std[:, None, None]).astype("float32")
        out = net(torch.from_numpy(xn[None]).to(DEVICE))[0, 0]
        z, p = out.cpu().numpy(), torch.sigmoid(out).cpu().numpy()
    return z, p, valid


def percent(p, valid):
    out = np.full(valid.shape, NONE, "uint8")
    out[valid] = np.round(p[valid] * 100).astype("uint8")
    return out


def probability(net, names, mean, std, block_id, season, calibration=None):
    """(band 1, raw): the probability of a block for a season in whole percent, calibrated if a calibration
    ({"a", "b"}) is given, and the network's own, which band 2 is made from."""
    z, p, valid = logits(net, names, mean, std, block_id, season)
    raw = percent(p, valid)
    if calibration is None:
        return raw, raw
    return percent(expit(calibration["a"] * z + calibration["b"]), valid), raw


def mapped(prob, k):
    """Band 2 from band 1: mangrove where band 1 >= k."""
    valid = prob != NONE
    return np.where(valid, valid & (prob >= k), NONE).astype("uint8")


def is_done(path, tags):
    if not path.exists():
        return False
    with rasterio.open(path) as src:
        found = src.tags()
    return all(found.get(key) == value for key, value in tags.items())


def write(path, prob, raw, block, tags, k):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with rasterio.open(part, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=2, dtype="uint8", crs=block.crs,
                       transform=block.transform(), nodata=NONE, compress="deflate", tiled=True, blockxsize=256,
                       blockysize=256) as dst:
        dst.write(np.stack([prob, mapped(raw, k)]))
        calibrated = "calibration" in tags
        dst.set_band_description(1, f"mangrove probability{', calibrated' if calibrated else ''}, % (0-100); 255 no "
                                    "input")
        dst.set_band_description(2, f"1 mangrove ({'uncalibrated ' if calibrated else ''}probability >= {k} %), 0 no "
                                    "mangrove, 255 no input")
        dst.update_tags(**tags)
    part.replace(path)


def main():
    parser = argparse.ArgumentParser(description="U-Net maps of the blocks")
    parser.add_argument("--season", choices=SEASONS, default=SEASON)
    season = parser.parse_args().season
    model_path = paths.MODELS / "unet.pt"
    if not model_path.exists():
        raise SystemExit("No models/unet.pt: run scripts/unet_train.py first")
    bundle = torch.load(model_path, map_location=DEVICE, weights_only=False)
    names, mean, std, threshold = bundle["features"], bundle["mean"], bundle["std"], bundle["threshold"]
    net = load_model(bundle)
    k = round(threshold * 100)
    calibration = bundle.get("calibration")

    blocks = load_blocks()
    for s in {SEASON, season}:
        missing = [r["block_id"] for r in blocks if not paths.composite_path(s, r["block_id"]).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} blocks have no composite of {s} ({', '.join(missing[:3])}...): run "
                             f"scripts/composites.py {s} first")
    this_model = model_id(model_path)
    print(f"U-Net maps of {len(blocks)} blocks, {season} (model {this_model}, threshold {threshold:.2f}, "
          f"epoch {bundle['epoch']}/{bundle['epochs']}, {len(names)} features)", flush=True)
    start = time.perf_counter()

    val = [r for r in blocks if r["split"] == "val"]
    label_counts = np.zeros(4, np.int64)
    probs = {}
    for r in val:
        label = read(r["block_id"])[1]
        probs[r["block_id"]] = probability(net, names, mean, std, r["block_id"], SEASON, calibration)
        label_counts += confusion(label, mapped(probs[r["block_id"]][1], k))
    plain = scores(label_counts)
    print(f"   {len(val)} val blocks of {SEASON}: IoU {plain['iou']:.4f} (training's own val score: "
          f"{bundle['val']['iou']:.4f})", flush=True)
    if season != SEASON:
        probs = {}

    tags = {"model": this_model, "season": season, "threshold": str(threshold)}
    if calibration is not None:
        k_raw = (k - 0.5) / 100  # band 2 is raw percent >= k, raw probability >= (k - 0.5) %
        tags.update(calibration=f"{calibration['a']},{calibration['b']}",
                    threshold_calibrated=str(float(expit(calibration["a"] * np.log(k_raw / (1 - k_raw))
                                                         + calibration["b"]))))
        print(f"   calibrated probabilities: a {calibration['a']:.4f}, b {calibration['b']:+.4f}; threshold "
              f"{float(tags['threshold_calibrated']):.3f} on that scale", flush=True)
    kept, step = 0, max(1, len(blocks) // 10)
    for i, r in enumerate(blocks, 1):
        path = paths.prediction_path(MODEL, season, r["block_id"])
        if is_done(path, tags):
            kept += 1
        else:
            prob = probs.pop(r["block_id"], None)
            if prob is None:
                prob = probability(net, names, mean, std, r["block_id"], season, calibration)
            write(path, *prob, r["block"], tags, k)
        if i % step == 0 or i == len(blocks):
            print(f"   blocks {i}/{len(blocks)} ({time.perf_counter() - start:.0f} s)", flush=True)
    size = sum(paths.prediction_path(MODEL, season, r["block_id"]).stat().st_size for r in blocks)
    print(f"Done: {len(blocks) - kept} blocks mapped, {kept} already done; {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
