"""U-Net calibration.

The U-Net's probabilities are overconfident on the side of mangrove: trained with the positive class weighted ~6
times (scripts/unet_train.py, pos_weight), it says 95-99 % where val holds ~77 % mangrove. Its map (band 2 of
scripts/unet_predict.py) does not care, as its threshold was chosen on val; anything that reads the probability as a
probability does, such as the HMM of stage 5 (docs/evolution.md), which weighs the evidence of each season by it.

Platt scaling: a logistic regression of the label on the network's logit z, p = sigmoid(a z + b), fitted on the
labelled pixels of the val blocks of 2019-20 (the same pixels the threshold was chosen on). It is monotone, so it
keeps the order of the pixels and therefore the map: band 2 stays the same, and the threshold has its equivalent on
the calibrated scale. a < 1 shrinks the overconfident logits; b moves them back from the weighting of training.

Stores {"a", "b"} under "calibration" in models/unet.pt, which changes the model's id, so scripts/unet_predict.py
maps every season again (band 1 calibrated, band 2 unchanged). The fit always starts from the network's own logits,
so a second run gives the same a and b. Writes in reports/tables:
  unet_calibration.csv         by split (val, on which it is fitted, and test, which only scores it) and bin of the
                               raw probability: share of the labelled pixels, mean raw and calibrated probability, and
                               the observed share of mangrove
  unet_calibration_scores.csv  by split: log loss, Brier score and expected calibration error (ECE, 10 equal bins),
                               raw and calibrated, with a and b

Run from the repository root after scripts/unet_train.py, before scripts/unet_predict.py:
    python scripts/unet_calibrate.py
"""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from mangrove import paths
from mangrove.dataset import SEASON, load_blocks, read
from unet_predict import DEVICE, load_model, logits
from unet_train import save, write_table

BINS = (0, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 1.0001)
ECE_BINS = 10


def labelled_logits(net, bundle, ids):
    """Logits and labels (0, 1) of the labelled pixels of the blocks of 2019-20."""
    zs, ys = [], []
    for b in ids:
        z, _, valid = logits(net, bundle["features"], bundle["mean"], bundle["std"], b, SEASON)
        y = read(b)[1]
        keep = valid & (y != 255)
        zs.append(z[keep])
        ys.append(y[keep])
    return np.concatenate(zs).astype("float64"), np.concatenate(ys).astype("float64")


def fit(z, y):
    """a, b of p = sigmoid(a z + b) by maximum likelihood."""
    s = 2 * y - 1

    def loss(w):
        m = s * (w[0] * z + w[1])
        g = expit(-m) * s  # d(-log sigmoid(m)) / d(a z + b) is -sigmoid(-m) s
        return -log_expit(m).mean(), np.array([-(g * z).mean(), -g.mean()])

    res = minimize(loss, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    if not res.success:
        raise SystemExit(f"Calibration did not converge: {res.message}")
    return float(res.x[0]), float(res.x[1])


def ece(p, y):
    edges = np.linspace(0, 1, ECE_BINS + 1)
    i = np.clip(np.digitize(p, edges) - 1, 0, ECE_BINS - 1)
    n = np.bincount(i, minlength=ECE_BINS)
    gap = np.abs(np.bincount(i, p, ECE_BINS) - np.bincount(i, y, ECE_BINS))
    return float(gap.sum() / n.sum())


def scores(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {"log_loss": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()),
            "brier": float(((p - y) ** 2).mean()), "ece": ece(p, y)}


def main():
    model_path = paths.MODELS / "unet.pt"
    if not model_path.exists():
        raise SystemExit("No models/unet.pt: run scripts/unet_train.py first")
    bundle = torch.load(model_path, map_location=DEVICE, weights_only=False)
    net = load_model(bundle)
    blocks = load_blocks()
    split_ids = {s: [r["block_id"] for r in blocks if r["split"] == s] for s in ("val", "test")}
    print(f"Calibration of the U-Net on {len(split_ids['val'])} val blocks of {SEASON}", flush=True)
    data = {s: labelled_logits(net, bundle, ids) for s, ids in split_ids.items()}
    a, b = fit(*data["val"])
    print(f"   p = sigmoid({a:.4f} z {b:+.4f})", flush=True)

    rows, score_rows = [], []
    for split, (z, y) in data.items():
        raw, cal = expit(z), expit(a * z + b)
        i = np.digitize(raw, BINS) - 1
        for k in range(len(BINS) - 1):
            m = i == k
            rows.append({"split": split, "raw_from": BINS[k], "raw_to": min(BINS[k + 1], 1.0),
                         "pixels_pct": round(100 * float(m.mean()), 2), "mean_raw": float(raw[m].mean()),
                         "mean_calibrated": float(cal[m].mean()), "observed": float(y[m].mean())})
        r, c = scores(raw, y), scores(cal, y)
        score_rows.append({"split": split, "pixels": int(y.size), "mangrove_pct": round(100 * float(y.mean()), 2),
                           **{f"{k}_raw": v for k, v in r.items()}, **{f"{k}_calibrated": v for k, v in c.items()},
                           "a": a, "b": b})
        print(f"   {split}: log loss {r['log_loss']:.4f} -> {c['log_loss']:.4f}, Brier {r['brier']:.4f} -> "
              f"{c['brier']:.4f}, ECE {r['ece']:.4f} -> {c['ece']:.4f}", flush=True)
    write_table("unet_calibration.csv", rows)
    write_table("unet_calibration_scores.csv", score_rows)

    bundle["calibration"] = {"a": a, "b": b, "fitted_on": f"val blocks, {SEASON}"}
    save(model_path, bundle)
    t = bundle["threshold"]
    print(f"Saved in {model_path}: threshold {t:.2f} is {expit(a * np.log(t / (1 - t)) + b):.3f} calibrated; "
          f"run scripts/unet_predict.py for every season again")


if __name__ == "__main__":
    main()
