"""Scores of a mangrove map against a label, shared by the Random Forest and the U-Net.

A confusion is the array [tn, fp, fn, tp] (the order of sklearn's confusion_matrix(...).ravel()) over the pixels
labelled 0 or 1; label 255 is ignored. Mangrove is the positive class. Confusions add up, so a split is scored by
summing the confusions of its blocks, not by averaging the scores of the blocks, which would weigh a block with a few
mangrove pixels as much as one full of them:

    total = sum(confusion(y, prob >= threshold) for y, prob in blocks_of_the_split)
    scores(total)  # {"iou": ..., "f1": ..., "precision": ..., "recall": ..., "overall": ...}

The threshold is chosen on val with sweep(), and test is scored once, with that threshold. Overall accuracy is
dominated by the many pixels without mangrove; IoU and F1 of mangrove say more (docs/state-of-the-art.md, section 8).
"""
import numpy as np

from mangrove.indices import ratio

IGNORE = 255


def _labelled(label, pred):
    """label and pred at the pixels whose label is not IGNORE, flattened."""
    label, pred = np.asarray(label), np.asarray(pred)
    if label.shape != pred.shape:
        raise ValueError(f"label {label.shape} and prediction {pred.shape} differ in shape")
    keep = label != IGNORE
    y, p = label[keep], pred[keep]
    if ((y != 0) & (y != 1)).any():
        raise ValueError(f"the label must hold only 0, 1 and {IGNORE}")
    return y, p


def confusion(label, pred):
    """[tn, fp, fn, tp] of a 0/1 or bool prediction against a label of 0, 1 and IGNORE."""
    y, p = _labelled(label, pred)
    if p.dtype.kind == "f" or (p.size and (p.min() < 0 or p.max() > 1)):
        raise ValueError("the prediction must be 0/1 or bool: threshold the probabilities first")
    return np.bincount(2 * y.astype(np.int64) + p, minlength=4)


def sweep(label, score, thresholds):
    """confusion(label, score >= t) for each threshold t, as an array of thresholds x 4. The score is a probability
    or any value that grows with mangrove, such as MVI. A float score is compared in its own dtype, as score >= t
    does with a Python float t."""
    y, s = _labelled(label, score)
    if np.isnan(s).any():
        raise ValueError("the score is NaN at a labelled pixel")
    t = np.atleast_1d(np.asarray(thresholds))
    if s.dtype.kind == "f":
        t = t.astype(s.dtype)
    out = np.empty((t.size, 4), np.int64)
    for cls, (below, above) in ((0, (0, 1)), (1, (2, 3))):  # label 0 gives tn and fp, label 1 fn and tp
        v = np.sort(s[y == cls])
        n_above = v.size - np.searchsorted(v, t, side="left")
        out[:, below], out[:, above] = v.size - n_above, n_above
    return out


def scores(counts):
    """IoU, F1, precision and recall of mangrove, and overall accuracy, of a confusion, or of an array of them with
    one per row (as sweep() gives them). NaN where undefined, e.g. precision when no pixel is mapped as mangrove."""
    tn, fp, fn, tp = np.moveaxis(np.asarray(counts, dtype=float), -1, 0)
    out = {"iou": ratio(tp, tp + fp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn), "precision": ratio(tp, tp + fp),
           "recall": ratio(tp, tp + fn), "overall": ratio(tp + tn, tn + fp + fn + tp)}
    return {k: float(v) if v.ndim == 0 else v for k, v in out.items()}
