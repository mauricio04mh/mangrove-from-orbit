"""Random Forest: the features of each pixel, and the probability of mangrove a fitted model gives it.

FEATURES are the 6 bands of mangrove.dataset.BANDS, the surface reflectance of the dry-season composite, and these
spectral indices (mangrove.indices). Left out: ARVI, an NDVI corrected for the atmosphere, which the surface
reflectance already is; NDWI, which CMRI already holds; and SIPI, whose denominator, NIR - Red, nears 0 over water
and bare ground.

Reflectance below 0 becomes 0 before anything else. Over dark water the atmospheric correction leaves NIR a little
below 0 (in 8 % of the pixels of the 2019-20 composites, nearly all of them sea), and a negative denominator turns
the sign of a normalized difference: open water would get an NDVI above 1 and pass for dense vegetation. With the
bands at 0 or above, the normalized differences stay within [-1, 1], and they are NaN where both bands are 0.

SPATIAL_FEATURES look beyond the pixel, so block_features() computes them on a whole block:
  elevation       the Copernicus DEM of the block (scripts/dem.py). It is a surface model of 2011-2015: over mangrove
                  it measures the canopy, and it does not change from season to season, so a mangrove lost since then
                  still stands in it.
  water_distance  metres to the nearest open water of the same composite (MNDWI > 0: sea, lagoons, channels), at most
                  WATER_CAP. Water beyond the block counts where another block covers it. Where none does, on the
                  edges of a zone, a pixel may lie nearer to water than it says: in 2019-20, 1.8 % of the labelled
                  mangrove and 15 % of the rest, pixels far from the water the block holds.
  nir_std         standard deviation of NIR and of NDVI in the TEXTURE x TEXTURE pixels around the pixel: the
  ndvi_std        texture of the canopy.
They are NaN where a band of the pixel itself is missing, like the spectral features.
"""
import copy
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from scipy import ndimage

from mangrove import paths
from mangrove.dataset import BANDS, SEASON, read_around
from mangrove.grid import BLOCK, RES
from mangrove.indices import INDICES

INDEX_FEATURES = ("ndvi", "mndwi", "mvi", "cmri", "ndmi", "nbr", "evi", "savi", "gci")
FEATURES = BANDS + INDEX_FEATURES
SPATIAL_FEATURES = ("elevation", "water_distance", "nir_std", "ndvi_std")
ALL_FEATURES = FEATURES + SPATIAL_FEATURES
WATER_CAP = 3000  # metres; 99 % of the mangrove of the 2019-20 labels lies nearer to open water
TEXTURE = 5  # pixels per side of the window of nir_std and ndvi_std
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


def water_distance(x, cap=WATER_CAP):
    """Metres from each pixel of x (bands x rows x cols) to the nearest pixel of open water (MNDWI > 0), at most cap.
    A pixel without data is not water."""
    water = features(x, ("mndwi",))[0] > 0
    if not water.any():
        return np.full(water.shape, cap, "float32")
    return np.minimum(ndimage.distance_transform_edt(~water) * RES, cap).astype("float32")


def local_std(a, size=TEXTURE):
    """Standard deviation of the values of a (rows x cols) in the size x size window around each pixel, leaving out
    NaN and the outside of a; NaN where the pixel itself is NaN."""
    ok = ~np.isnan(a)
    v = np.where(ok, a, 0).astype("float64")
    n, s1, s2 = (ndimage.uniform_filter(b, size, mode="constant") for b in (ok.astype("float64"), v, v * v))
    with np.errstate(divide="ignore", invalid="ignore"):
        var = s2 / n - (s1 / n) ** 2
    return np.where(ok, np.sqrt(np.maximum(var, 0)), np.nan).astype("float32")


def elevation(block_id):
    """The block's elevation (paths.dem_path, written by scripts/dem.py): float32 metres, NaN where missing."""
    with rasterio.open(paths.dem_path(block_id)) as src:
        return src.read(1).astype("float32", copy=False)


def block_features(block_id, season=SEASON, names=FEATURES):
    """Features of every pixel of a block for a season: float32, one feature of names (any of ALL_FEATURES) per entry
    of the first axis x rows x cols."""
    unknown = [n for n in names if n not in ALL_FEATURES]
    if unknown:
        raise ValueError(f"unknown features {unknown}; they are among {ALL_FEATURES}")
    texture = TEXTURE // 2 if {"nir_std", "ndvi_std"} & set(names) else 0
    margin = max(texture, WATER_CAP // RES if "water_distance" in names else 0)
    around = read_around(block_id, margin, season)

    def inner(a, m):  # the block, from an array that has m pixels around it
        return a[..., m:m + BLOCK, m:m + BLOCK]

    x = inner(around, margin)
    t0, t1 = margin - texture, margin + BLOCK + texture
    near = around[:, t0:t1, t0:t1]  # the block with texture pixels around it
    out = np.full((len(names), BLOCK, BLOCK), np.nan, "float32")
    for i, name in enumerate(names):
        if name in FEATURES:
            out[i] = features(x, (name,))[0]
        elif name == "elevation":
            out[i] = elevation(block_id)
        elif name == "water_distance":
            out[i] = inner(water_distance(around), margin)
        else:  # nir_std, ndvi_std
            out[i] = inner(local_std(features(near, (name.removesuffix("_std"),))[0]), texture)
    out[:, np.isnan(x).any(0)] = np.nan
    return out


def sample_features(bands, spatial, names=FEATURES):
    """Features of drawn pixels (scripts/rf_samples.py), pixels x names as scikit-learn wants them, from their bands
    (pixels x BANDS) and their SPATIAL_FEATURES (pixels x 4), which block_features() gave when they were drawn."""
    unknown = [n for n in names if n not in ALL_FEATURES]
    if unknown:
        raise ValueError(f"unknown features {unknown}; they are among {ALL_FEATURES}")
    spectral = [n for n in names if n in FEATURES]
    columns = dict(zip(spectral, features(np.asarray(bands).T, spectral))) if spectral else {}
    columns.update((n, spatial[:, SPATIAL_FEATURES.index(n)]) for n in names if n in SPATIAL_FEATURES)
    return np.column_stack([columns[n] for n in names]).astype("float32", copy=False)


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
