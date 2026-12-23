"""Random Forest: the features of each pixel, and the probability of mangrove a fitted model gives it.

The features are the 6 bands of mangrove.dataset.BANDS, the surface reflectance of the dry-season composite, and
these spectral indices (mangrove.indices). Left out: ARVI, an NDVI corrected for the atmosphere, which the surface
reflectance already is; NDWI, which CMRI already holds; and SIPI, whose denominator, NIR - Red, nears 0 over water
and bare ground.

Reflectance below 0 becomes 0 before anything else. Over dark water the atmospheric correction leaves NIR a little
below 0 (in 8 % of the pixels of the 2019-20 composites, nearly all of them sea), and a negative denominator turns
the sign of a normalized difference: open water would get an NDVI above 1 and pass for dense vegetation. With the
bands at 0 or above, the normalized differences stay within [-1, 1], and they are NaN where both bands are 0.
"""
import copy
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from mangrove.dataset import BANDS
from mangrove.indices import INDICES

INDEX_FEATURES = ("ndvi", "mndwi", "mvi", "cmri", "ndmi", "nbr", "evi", "savi", "gci")
FEATURES = BANDS + INDEX_FEATURES
CHUNK = 1 << 16  # rows per task of mangrove_probability


def features(x, names=FEATURES):
    """Features of pixels whose inputs have the bands of BANDS on the first axis: bands x rows x cols, as
    mangrove.dataset.read() returns them, or bands x pixels. Returns float32 with one feature of names per entry of
    the first axis, NaN where an input is missing or an index is undefined; bands below 0 are 0, in the indices
    too. scikit-learn wants pixels x features: transpose a bands x pixels result with .T."""
    if len(x) != len(BANDS):
        raise ValueError(f"expected the {len(BANDS)} bands of mangrove.dataset.BANDS on the first axis, "
                         f"got shape {np.shape(x)}")
    bands = dict(zip(BANDS, np.maximum(x, 0)))  # NaN stays NaN
    return np.stack([bands[n] if n in bands else INDICES[n](bands) for n in names]).astype("float32", copy=False)


def mangrove_probability(model, x):
    """Probability of mangrove (label 1) that a fitted forest gives each row of x (pixels x features), the same in
    every run. A forest's predict_proba on several cores adds the trees up in the order they finish, so the last bit
    of a probability can change from run to run, and a pixel right at the threshold with it. Here the rows are split
    among the cores instead, and each core adds the trees up in their order."""
    single = copy.copy(model)
    single.n_jobs = 1
    column = list(model.classes_).index(1)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(lambda rows: single.predict_proba(rows)[:, column],
                              (x[i:i + CHUNK] for i in range(0, len(x), CHUNK))))
    return np.concatenate(parts) if parts else np.empty(0)


def model_id(path):
    """First 16 hex digits of the sha256 of a model file: the "model" tag of the maps made with it."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:16]
