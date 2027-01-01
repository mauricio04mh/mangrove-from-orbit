"""State of the mangrove canopy in each season (docs/health.md): the indices, what is normal, and the classes.

It is a relative health, seen from the satellite: how green, moist and dense the canopy is next to the rest of the
mangrove of its region. It is not ecological health, which needs field data.

Which pixels. block() gives, for each season, the mangrove of the filtered maps of stage 5 (scripts/evolution_maps.py),
without the pixels that look hazy or cloudy in that season's composite (mangrove.evolution.hazy): haze lowers every
index of a healthy canopy. In the north, 2017-18 has much of it.

What is normal. The composites of the seasons differ as a whole (their dates, the light, thin haze), and not alike in
both regions. That difference is measured outside the mangrove: control() picks other vegetation of the region, and what
moves it moves the images. Measured on the mangrove itself, it would erase any change of the whole mangrove: in the
north its near infrared rises by nearly half from 2017-18 to 2024-25 while that of the other vegetation hardly moves
(docs/health.md). fit_reference() gives the Reference of a region:
  gain           what each band of a season must be multiplied by to look like the BASE season: the median ratio between
                 both over the control pixels. It is done on the bands, not on the indices: a shift of an index would
                 suit the typical canopy and move the sparse and the dense ones by the wrong amount
  median, spread of each index in the base season, over the stable mangrove: mangrove, and seen without haze, in every
                 season
  change_spread  of the change of the anomaly from each season to the next in the stable mangrove
and from it, Reference gives for any pixel:
  indices()      its indices as if seen in the base season
  anomaly()      how far it is from the typical canopy of its region in the base season, in spreads: below 0, less green
                 and moist. The mean of ANOMALY_INDICES: vigour and moisture, as greenness alone fails under tides.
                 Dwarf mangrove is low by nature: a low anomaly is not damage
  change()       how much its anomaly moved since the season before, in change_spreads: this one compares each pixel with
                 itself, so it does not take a species for a disease
The price: weather that favours the other vegetation and the mangrove alike is taken for a difference between images,
and a change of the control alone (crops, a drought on dry land) would pass to the mangrove with the sign reversed.

Classes. A mixture of Gaussians on the principal components of the corrected indices of all the seasons together, so
that a class means the same in each. Classes are numbered from the least green and moist (1) up; what each one is
(dead, stressed, dwarf, dense) must be read from its indices and from high-resolution images, not from its number.
undark() corrects them afterwards: over dark wet ground the red is so low that sparse bushes get the indices of a closed
canopy, but not its near infrared.
"""
from dataclasses import dataclass

import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import BANDS, SEASON, SEASONS, counted, read
from mangrove.evolution import HAZE, MIN_CLEAR, read_band
from mangrove.indices import INDICES

HEALTH_INDICES = ("ndvi", "evi", "ndmi", "nbr", "gci", "sipi", "arvi")  # SAVI left out: EVI already says the same
ANOMALY_INDICES = ("ndvi", "ndmi")
BASE = SEASON  # 2019-20: the season of the labels, with clean composites in both regions
CONTROL_NDVI = 0.6
LIMIT = 5  # spreads from the median at which an index is cut: SIPI and GCI run away over dark or bare pixels
GROUPS = {"dense": (4, 5), "sparse": (2, 3), "water_or_dead": (1,)}  # the five classes, joined by what
# high-resolution photos can tell apart (docs/health.md)
DARK_NIR = .16  # corrected near infrared below which a dense class is not believed (undark)
IQR_TO_SD = 1.349  # interquartile range of a normal distribution of spread 1


def index_values(x):
    """HEALTH_INDICES of reflectances (bands x ...): float32, indices x ..., NaN where one is undefined. Reflectance
    below 0 counts as 0, as in mangrove.rf.features."""
    bands = dict(zip(BANDS, np.maximum(x, 0)))
    return np.stack([INDICES[n](bands) for n in HEALTH_INDICES]).astype("float32")


def undark(classes, nir):
    """Classes of pixels, with those of the dense group whose corrected near infrared is below DARK_NIR moved to the
    greenest class of the sparse group, which they resemble in tree cover (docs/health.md)."""
    return np.where(np.isin(classes, GROUPS["dense"]) & (nir < DARK_NIR), max(GROUPS["sparse"]), classes).astype("uint8")


def change_path(block_id):
    """Filtered maps of a block, from scripts/evolution_maps.py: bands 1 to 3 are the mangrove of each of SEASONS."""
    return paths.CHANGE / "unet" / f"{block_id}.tif"


def health_path(season, block_id):
    return paths.HEALTH / season / f"{block_id}.tif"


def block(block_id):
    """(mangrove, seen, x) of a block, seasons x rows x cols each (x, the reflectances, has the bands on a second
    axis): the filtered mangrove of each season, and whether the pixel is mangrove and can be assessed in it (no haze,
    every index defined)."""
    mangrove, seen, reflectance = [], [], []
    for i, s in enumerate(SEASONS):
        x = read(block_id, s)[0]
        m = read_band(change_path(block_id), i + 1) == 1
        with np.errstate(invalid="ignore"):
            clean = m & (x[BANDS.index("blue")] <= HAZE)  # False where missing
        clean[clean] = np.isfinite(index_values(x[:, clean])).all(0)
        mangrove.append(m)
        seen.append(clean)
        reflectance.append(x)
    return np.stack(mangrove), np.stack(seen), np.stack(reflectance)


def middle_and_spread(v):
    """Median and robust spread over the last axis: the interquartile range on the scale of a standard deviation."""
    low, middle, high = np.nanpercentile(v, [25, 50, 75], axis=-1)
    return middle, np.maximum((high - low) / IQR_TO_SD, 1e-6)


@dataclass
class Reference:
    """What is normal in a region. See the module's docstring."""
    gain: np.ndarray  # seasons x bands
    median: np.ndarray  # indices
    spread: np.ndarray
    change_spread: np.ndarray  # seasons; NaN in the first

    def indices(self, x, t):
        """Corrected indices of pixels (bands x pixels) of the season of index t of SEASONS."""
        return index_values(x * self.gain[t][:, None].astype("float32"))

    def anomaly(self, v):
        """Anomaly of pixels from their corrected indices, indices x pixels."""
        k = [HEALTH_INDICES.index(n) for n in ANOMALY_INDICES]
        return np.clip((v[k] - self.median[k, None]) / self.spread[k, None], -LIMIT, LIMIT).mean(0)

    def change(self, before, after, t):
        """Change of the anomaly from the season of index t - 1 to that of t, in spreads of the region's."""
        return (after - before) / self.change_spread[t]


def control(block_id, x):
    """Pixels of a block (bool) that tell how the images differ: vegetation that neither GMW nor WorldCover has as
    mangrove, green in the base season (NDVI above CONTROL_NDVI) and seen without haze, with enough clear dates, in every
    season. Only the base season decides that it is green: asking it of all would leave out what changed."""
    ok = counted(block_id) & (read_band(paths.label_path("2020", block_id), 1) == 0)
    for i, s in enumerate(SEASONS):
        with rasterio.open(paths.composite_path(s, block_id)) as src:
            ok &= src.read(src.descriptions.index("clear_dates") + 1) >= MIN_CLEAR
        with np.errstate(invalid="ignore"):
            ok &= np.isfinite(x[i]).all(0) & (x[i, BANDS.index("blue")] <= HAZE)
    green = INDICES["ndvi"](dict(zip(BANDS, np.maximum(x[SEASONS.index(BASE)], 0)))) > CONTROL_NDVI
    return ok & green


def fit_reference(stable, other):
    """Reference of a region from the reflectances of its stable mangrove and of its control pixels, seasons x bands x
    pixels each."""
    base = np.maximum(other[SEASONS.index(BASE)], 1e-3)
    gain = np.median(base / np.maximum(other, 1e-3), axis=2)
    ref = Reference(gain, None, None, np.full(len(SEASONS), np.nan))
    v = [ref.indices(stable[t], t) for t in range(len(SEASONS))]
    ref.median, ref.spread = middle_and_spread(v[SEASONS.index(BASE)])
    a = [ref.anomaly(i) for i in v]
    for t in range(1, len(SEASONS)):
        ref.change_spread[t] = middle_and_spread(a[t] - a[t - 1])[1]
    return ref


@dataclass
class Classes:
    """A fitted classification: standardise and cut, principal components, mixture, and the order of the classes."""
    centre: np.ndarray
    spread: np.ndarray
    pca: object
    mixture: object
    order: np.ndarray  # class number (0 the least green and moist) of each component of the mixture

    def components(self, corrected):
        z = np.clip((corrected.T - self.centre) / self.spread, -LIMIT, LIMIT)
        return self.pca.transform(z)

    def predict(self, corrected):
        """(class from 1 up, probability of that class) of pixels, indices x pixels."""
        p = self.mixture.predict_proba(self.components(corrected))
        best = p.argmax(1)
        return (self.order[best] + 1).astype("uint8"), p[np.arange(len(best)), best]


def fit_classes(corrected, k, seed, variance=0.95):
    """Classes with k groups from corrected indices, indices x pixels. Keeps the principal components that hold the
    given share of the variance."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    centre, spread = middle_and_spread(corrected)
    z = np.clip((corrected.T - centre) / spread, -LIMIT, LIMIT)
    pca = PCA(variance, svd_solver="full").fit(z)
    mixture = GaussianMixture(k, n_init=3, reg_covar=1e-4, random_state=seed).fit(pca.transform(z))
    found = mixture.predict(pca.transform(z))
    pick = [HEALTH_INDICES.index(n) for n in ANOMALY_INDICES]
    level = np.array([z[found == i][:, pick].mean() if (found == i).any() else np.inf for i in range(k)])
    order = np.empty(k, int)
    order[level.argsort()] = np.arange(k)
    return Classes(centre, spread, pca, mixture, order)


def mhi(values):
    """Mangrove Health Index in percent, from HEALTH_INDICES values: 102.12 NBR - 4.64 GCI + 178.15 SIPI + 159.53 ARVI
    - 252.39, cut to 0-100. A regression fitted in Indonesia: only for comparison with the literature, not calibrated
    for Cuba, and on raw indices, so it carries the differences between seasons."""
    v = dict(zip(HEALTH_INDICES, values))
    return np.clip(102.12 * v["nbr"] - 4.64 * v["gci"] + 178.15 * v["sipi"] + 159.53 * v["arvi"] - 252.39, 0, 100)
