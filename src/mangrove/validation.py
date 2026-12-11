"""Validation sample: its strata, and estimates of area and accuracy from the points labelled by hand.

The sample is stratified by what the three maps of the 2020 label say about each pixel that counts in a block
(labels/votes_2020), separately in the test region and in the rest of Cuba:
  three_maps   the three maps see mangrove
  two_maps     two of them do
  one_map      one of them does
  within_300m  none does, but one of them sees mangrove within 300 m
  within_1km   none does, and the nearest mangrove of any of them is 300 m to 1 km away
Pixels farther than 1 km from the mangrove of every map are assumed to be non-mangrove and are not sampled.

These strata are not the classes of the maps being assessed, so totals and ratios of totals are estimated as in
Stehman (2014), "Estimating area and map accuracy for stratified random sampling when the strata are different
from the map classes", International Journal of Remote Sensing 35(13).
"""
import math

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import distance_transform_edt

from mangrove import paths
from mangrove.grid import BLOCK, _lonlat_bounds

STRATA = ("three_maps", "two_maps", "one_map", "within_300m", "within_1km")  # codes 1 to 5; 0: not sampled
NEAR, FAR = 30, 100  # pixels: 300 m and 1 km
MAPS = {"gmw": 1, "worldcover": 2, "hgmf": 4}  # bit of each map in votes_2020
LABEL_VOTES = (3, 5, 7)  # votes where the 2020 label is 1: GMW and at least one other map
PIXEL_HA = 0.01


def region(split):
    """Region of a block for the sample: the test region, or the rest of Cuba."""
    return "test" if split == "test" else "rest"


def mapped(votes):
    """Whether each map, and the 2020 label, sees mangrove at the given votes."""
    out = {name: (votes & bit) > 0 for name, bit in MAPS.items()}
    out["label"] = np.isin(votes, LABEL_VOTES)
    return out


def _near(block, blocks):
    """The blocks, this one included, that come within 1 km of it (with room to spare)."""
    w, s, e, n = _lonlat_bounds(block)
    m = 0.012  # degrees: 1.2 to 1.3 km in Cuba
    return [b for b in blocks if (lambda o: o[0] < e + m and o[2] > w - m and o[1] < n + m and o[3] > s - m)(
        _lonlat_bounds(b))]


def distance_to_mangrove(block, blocks):
    """Distance in pixels from each pixel of a block to the nearest pixel where some map sees mangrove, looking
    1 km into the blocks around it: together they hold every vote, since each place counts in one block."""
    size = BLOCK + 2 * FAR
    transform = block.transform() * Affine.translation(-FAR, -FAR)
    seen = np.zeros((size, size), bool)
    for other in _near(block, blocks):
        votes = np.full((size, size), 255, "uint8")
        with rasterio.open(paths.label_path("votes_2020", other.id)) as src:
            reproject(rasterio.band(src, 1), votes, dst_transform=transform, dst_crs=block.crs, dst_nodata=255,
                      resampling=Resampling.nearest)
        seen |= (votes != 255) & (votes > 0)
    if not seen.any():
        return np.full((BLOCK, BLOCK), np.inf)
    return distance_transform_edt(~seen)[FAR:-FAR, FAR:-FAR]


def strata(block, blocks):
    """Stratum code of every pixel of a block: the position in STRATA plus 1, or 0 where it is not sampled."""
    with rasterio.open(paths.label_path("votes_2020", block.id)) as src:
        votes = src.read(1)
    maps = sum((votes >> bit) & 1 for bit in range(3))
    distance = distance_to_mangrove(block, blocks)
    code = np.select([maps == 3, maps == 2, maps == 1, distance <= NEAR, distance <= FAR], [1, 2, 3, 4, 5], 0)
    return np.where(votes != 255, code, 0).astype("uint8")


def _strata_moments(values, stratum, sizes):
    """For each stratum: its size, sample size, and the means and covariance matrix of the variables."""
    for h, size in sizes.items():
        v = values[:, stratum == h].astype(float)
        n = v.shape[1]
        cov = np.cov(v, ddof=1).reshape(len(values), len(values)) if n > 1 else np.full((len(values),) * 2, np.nan)
        yield size, n, v.mean(1) if n else np.full(len(values), np.nan), cov


def total(y, stratum, sizes):
    """Estimate and standard error of the population total of a variable, from its values y at the sample units
    and their strata; sizes gives the population units of each stratum."""
    est = var = 0.0
    for size, n, mean, cov in _strata_moments(np.array([y]), stratum, sizes):
        est += size * mean[0]
        var += size ** 2 * (1 - n / size) * cov[0, 0] / n if n else math.nan
    return est, math.sqrt(var)


def ratio(y, x, stratum, sizes):
    """Estimate and standard error of the ratio of the population totals of two variables (Stehman 2014,
    equations 27 and 28): accuracies are ratios, such as mapped and true mangrove over mapped mangrove."""
    moments = list(_strata_moments(np.array([y, x]), stratum, sizes))
    y_total = sum(size * mean[0] for size, _, mean, _ in moments)
    x_total = sum(size * mean[1] for size, _, mean, _ in moments)
    if not x_total:
        return math.nan, math.nan
    r = y_total / x_total
    var = sum(size ** 2 * (1 - n / size) * (cov[0, 0] + r ** 2 * cov[1, 1] - 2 * r * cov[0, 1]) / n if n else math.nan
              for size, n, _, cov in moments) / x_total ** 2
    return r, math.sqrt(var)


def assess(reference, mapped_, stratum, sizes, domain=None):
    """Mangrove area of the reference (ha), and overall, user's and producer's accuracy of a map's mangrove, each
    as (estimate, half-width of the 95 % confidence interval), in a domain of the population (all of it if None).
    reference and mapped_ say, for each sample unit, whether it is mangrove in the reference and in the map."""
    d = np.ones(len(reference), bool) if domain is None else np.asarray(domain)
    r, m = np.asarray(reference) & d, np.asarray(mapped_) & d

    def ci(estimate_se, scale=1.0):
        return estimate_se[0] * scale, 1.96 * estimate_se[1] * scale

    return {"reference_ha": ci(total(r, stratum, sizes), PIXEL_HA),
            "overall": ci(ratio(d & (np.asarray(reference) == np.asarray(mapped_)), d, stratum, sizes)),
            "users": ci(ratio(r & m, m, stratum, sizes)),
            "producers": ci(ratio(r & m, r, stratum, sizes))}
