"""Random Forest pixel samples.

Draws the pixels the Random Forest learns from and is tuned on, so that scripts/rf_train.py does not read the blocks
again. It writes three samples to data/processed/rf_samples/:
  train.npz  the pixels the forest learns from, in the train blocks: as many mangrove pixels as non-mangrove ones
             (PER_CLASS each, or all the mangrove if there is less), the non-mangrove ones split among the strata by
             NEGATIVE_SHARES, so the forest sees the cases it can confuse. Within a stratum every pixel of the train
             blocks has the same chance.
  zones.npz  a simple random sample of the labelled pixels of each train zone (ZONE_PIXELS each), with mangrove in
             its real proportion: it scores the folds of the spatial cross-validation, each zone in turn left out.
             A pixel can be in train.npz too, but a fold never scores a zone it learnt from.
  val.npz    a simple random sample of the labelled pixels of the val blocks (VAL_PIXELS). Scores and the decision
             threshold chosen on it estimate those of the whole val zone; on a balanced sample, the threshold would
             come out as biased as 0.5 is for a forest trained on balanced data.
Each holds one row per pixel:
  bands     float32, pixels x 6, the bands of mangrove.dataset.BANDS as the composite gives them
  spatial   float32, pixels x 4, the SPATIAL_FEATURES of mangrove.rf, which need the whole block
  label     uint8, 0 or 1 (a pixel the label ignores, or one that counts in another block, is never drawn)
  stratum   uint8, index in strata_names
  block     int16, index in block_ids; block_zones gives the zone of each block
  pixel     uint32, row * 1024 + col in the block
The features come from bands and spatial when training (mangrove.rf.sample_features), so the spectral indices can
change without drawing again. Also writes reports/tables/rf_samples.csv: labelled and drawn pixels by sample and
stratum.

The stratum of a labelled pixel:
  mangrove       label 1
  near_mangrove  label 0 within NEAR metres of a pixel that GMW or WorldCover calls mangrove: the edge where the two
                 maps disagree, and the channels, mud and ponds beside the mangrove
  vegetation     label 0 farther away, NDVI >= VEGETATION_NDVI: forest, swamp, crops
  other          label 0 farther away, lower NDVI: open water, bare ground, salt flats, towns
In the 2019-20 composites the NDVI of the non-mangrove pixels has two modes, water near -0.6 and vegetation between
0.3 and 0.8, and almost no pixel between 0 and 0.2.

The blocks are read twice: first to count the pixels of each stratum, then, once it is known how many pixels each
block gives, as one draw without replacement over the whole split would give them, to draw them. Blocks are read in
parallel, each with its own seed, so the samples are the same in every run.

Run from the repository root after scripts/dem.py:
    python scripts/rf_samples.py
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio
from scipy import ndimage

from mangrove import paths
from mangrove.dataset import BANDS, load_blocks, read
from mangrove.grid import RES
from mangrove.rf import SPATIAL_FEATURES, block_features, features

SEED = 2020
PER_CLASS = 200_000  # train pixels of each class
NEGATIVE_SHARES = {"near_mangrove": 0.45, "vegetation": 0.35, "other": 0.20}  # labelled: 0.19, 0.42, 0.39
STRATA = ("mangrove", *NEGATIVE_SHARES)
NEAR = 300  # metres
VEGETATION_NDVI = 0.2
ZONE_PIXELS = 500_000
VAL_PIXELS = 1_000_000
NONE = 255
WORKERS = min(8, os.cpu_count() or 1)


def strata_of(block_id):
    """Inputs, label and stratum of each pixel of a block (NONE where it has no label 0 or 1)."""
    x, y = read(block_id)
    with rasterio.open(paths.label_path("2020", block_id)) as src:
        mapped = src.read(1) >= 1  # 1 both maps, 2 only GMW, 3 only WorldCover
    near = (ndimage.distance_transform_edt(~mapped) * RES <= NEAR) if mapped.any() else np.zeros(y.shape, bool)
    vegetation = features(x, ("ndvi",))[0] >= VEGETATION_NDVI  # NaN is not vegetation
    strata = np.select([y == 1, (y == 0) & near, (y == 0) & vegetation, y == 0], [0, 1, 2, 3], NONE).astype("uint8")
    return x, y, strata


def count(block_id):
    """Labelled pixels of each stratum in a block."""
    strata = strata_of(block_id)[2]
    return np.bincount(strata[strata != NONE], minlength=len(STRATA))


def draw(task):
    """The drawn pixels of one block for each sample it takes part in: bands, spatial, label, stratum, pixel."""
    block_id, wanted = task
    x, y, strata = strata_of(block_id)
    strata, y = strata.ravel(), y.ravel()
    spatial = block_features(block_id, names=SPATIAL_FEATURES).reshape(len(SPATIAL_FEATURES), -1)
    out = {}
    for name, (n, seed) in wanted.items():
        rng = np.random.default_rng(seed)
        pixel = np.sort(np.concatenate([rng.choice(np.flatnonzero(strata == s), k, replace=False)
                                        for s, k in enumerate(n)]))
        out[name] = (x.reshape(len(BANDS), -1)[:, pixel].T, spatial[:, pixel].T, y[pixel], strata[pixel],
                     pixel.astype("uint32"))
    return out


def stratified(counts, rng):
    """Pixels to draw from each block (rows) and stratum (columns) for train.npz."""
    per_class = min(PER_CLASS, int(counts[:, 0].sum()))
    quotas = [per_class, *(round(per_class * share) for share in NEGATIVE_SHARES.values())]
    return np.column_stack([rng.multivariate_hypergeometric(counts[:, s], min(q, int(counts[:, s].sum())))
                            for s, q in enumerate(quotas)])


def simple(counts, n, rng):
    """Pixels to draw from each block and stratum for a simple random sample of n labelled pixels."""
    return rng.multivariate_hypergeometric(counts.ravel(), min(n, int(counts.sum()))).reshape(counts.shape)


def save(path, **arrays):
    """npz written under another name first, so that an interrupted run leaves no partial file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez(f, **arrays)
    part.replace(path)


def main():
    rows = [r for r in load_blocks() if r["split"] in ("train", "val")]
    ids, zones, splits = ([r[k] for r in rows] for k in ("block_id", "zone", "split"))
    with ProcessPoolExecutor(WORKERS) as pool:
        print(f"1/2 Pixels of each stratum in {len(ids)} blocks")
        counts = np.array(list(pool.map(count, ids)))
        train = [i for i, s in enumerate(splits) if s == "train"]
        val = [i for i, s in enumerate(splits) if s == "val"]
        plans = {"train": {i: n for i, n in zip(train, stratified(counts[train], np.random.default_rng([SEED, 0])))},
                 "zones": {}, "val": {i: n for i, n in zip(val, simple(counts[val], VAL_PIXELS,
                                                                       np.random.default_rng([SEED, 2])))}}
        for z, zone in enumerate(sorted({zones[i] for i in train})):
            members = [i for i in train if zones[i] == zone]
            drawn = simple(counts[members], ZONE_PIXELS, np.random.default_rng([SEED, 1, z]))
            plans["zones"].update(zip(members, drawn))
        print("2/2 Drawing")
        tasks = [(ids[i], {name: (plan[i], [SEED, k, i]) for k, (name, plan) in enumerate(plans.items()) if i in plan})
                 for i in range(len(ids))]
        parts = list(pool.map(draw, tasks))
    table = []
    for name, plan in plans.items():
        members = sorted(plan)
        bands, spatial, label, stratum, pixel = (np.concatenate(a) for a in zip(*(parts[i][name] for i in members)))
        block = np.repeat(np.arange(len(members), dtype="int16"), [len(parts[i][name][2]) for i in members])
        save(paths.RF_SAMPLES / f"{name}.npz", bands=bands, spatial=spatial, label=label, stratum=stratum,
             block=block, pixel=pixel, band_names=np.array(BANDS), spatial_names=np.array(SPATIAL_FEATURES),
             strata_names=np.array(STRATA), block_ids=np.array([ids[i] for i in members]),
             block_zones=np.array([zones[i] for i in members]))
        labelled = counts[members].sum(0)
        found = np.bincount(stratum, minlength=len(STRATA))
        table += [{"sample": name, "stratum": s, "labelled": int(labelled[k]), "drawn": int(found[k])}
                  for k, s in enumerate(STRATA)]
        print(f"   {name}: {len(label):,} pixels from {len(members)} blocks, {label.mean():.1%} mangrove ("
              + ", ".join(f"{s} {found[k]:,} of {labelled[k]:,}" for k, s in enumerate(STRATA)) + ")")
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / "rf_samples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    main()
