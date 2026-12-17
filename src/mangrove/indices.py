"""Spectral indices computed from surface reflectance (0 to 1).

Each index takes a mapping from band name to array (or number), with the names of Earth Search and of
mangrove.dataset.BANDS: blue, green, red, nir, swir16, swir22.

  NDVI  = (NIR - Red) / (NIR + Red)                      vegetation vigour
  MNDWI = (Green - SWIR1) / (Green + SWIR1)              open water
  MVI   = (NIR - Green) / (SWIR1 - Green)                mangrove (Baloloy et al., 2020)
  CMRI  = NDVI - NDWI, with NDWI = (Green - NIR) / (Green + NIR)
  NDMI  = (NIR - SWIR1) / (NIR + SWIR1)                  canopy moisture
  EVI   = 2.5 (NIR - Red) / (NIR + 6 Red - 7.5 Blue + 1)
  SAVI  = 1.5 (NIR - Red) / (NIR + Red + 0.5)
  GCI   = NIR / Green - 1                                chlorophyll
  NBR   = (NIR - SWIR2) / (NIR + SWIR2)                  damage, loss of moisture
  SIPI  = (NIR - Blue) / (NIR - Red)                     pigments
  ARVI  = (NIR - (2 Red - Blue)) / (NIR + (2 Red - Blue))

An index is NaN where an input is NaN or its denominator is 0. Values are not clipped: MVI grows large where SWIR1
nears Green, which a tree does not mind (it only compares values with thresholds), but a plot may need a clip.
"""
import numpy as np


def ratio(a, b):
    """a / b, NaN where it is undefined instead of inf and a warning."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = np.divide(a, b)
    return np.where(np.isfinite(q), q, np.nan)


def ndvi(b):
    return ratio(b["nir"] - b["red"], b["nir"] + b["red"])


def mndwi(b):
    return ratio(b["green"] - b["swir16"], b["green"] + b["swir16"])


def mvi(b):
    return ratio(b["nir"] - b["green"], b["swir16"] - b["green"])


def ndwi(b):
    return ratio(b["green"] - b["nir"], b["green"] + b["nir"])


def cmri(b):
    return ndvi(b) - ndwi(b)


def ndmi(b):
    return ratio(b["nir"] - b["swir16"], b["nir"] + b["swir16"])


def evi(b):
    return 2.5 * ratio(b["nir"] - b["red"], b["nir"] + 6 * b["red"] - 7.5 * b["blue"] + 1)


def savi(b):
    return 1.5 * ratio(b["nir"] - b["red"], b["nir"] + b["red"] + 0.5)


def gci(b):
    return ratio(b["nir"], b["green"]) - 1


def nbr(b):
    return ratio(b["nir"] - b["swir22"], b["nir"] + b["swir22"])


def sipi(b):
    return ratio(b["nir"] - b["blue"], b["nir"] - b["red"])


def arvi(b):
    rb = 2 * b["red"] - b["blue"]
    return ratio(b["nir"] - rb, b["nir"] + rb)


INDICES = {f.__name__: f for f in (ndvi, mndwi, mvi, ndwi, cmri, ndmi, evi, savi, gci, nbr, sipi, arvi)}
