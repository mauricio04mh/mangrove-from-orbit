"""Health, step 2: the maps of canopy state and the table by zone.

Writes data/processed/health/<season>/<block>.tif on the block's grid, int16, NONE (-32768) where the pixel is not
mangrove in that season or cannot be assessed (haze):
  band 1  class, 1 the least green and moist (scripts/health_model.py, reports/tables/health_classes.csv), with the
          dark pixels of the dense classes moved to the sparse ones (mangrove.health.undark)
  band 2  probability of the class before that move, in percent
  band 3  anomaly x 100: distance to the typical canopy of its region in 2019-20, in spreads; below 0, less green and moist
  band 4  Mangrove Health Index, 0 to 100, only for comparison (mangrove.health.mhi)

and reports/tables/health_by_zone.csv, by zone and split (with totals) and season:
  mangrove_ha, assessed_pct   mangrove of the filtered maps, and the share of it seen without haze
  class_<c>_pct               share of the assessed mangrove in each class
  dense, sparse, water_or_dead (_pct)  the same shares with the classes joined in mangrove.health.GROUPS; dense_low and
                              dense_high are its 95 % interval, made like that of the anomaly
  anomaly (_low, _high)       mean anomaly, with its 95 % interval from resampling the blocks BOOTSTRAP times:
                              neighbouring pixels are alike, so the block is the unit that varies. Empty with one block
  poor_pct                    share of the assessed mangrove with an anomaly of POOR or less (dwarf mangrove included)
  change (_low, _high)        mean change of each pixel against itself since the season before, over the pixels
                              assessed in both, in spreads of the change in the region (mangrove.health)
  worse_pct, better_pct       share of those pixels that fell or rose by STEP or more
  mhi                         mean Mangrove Health Index

The anomaly is relative to the region's typical canopy in 2019-20: do not compare its level between regions, only its
change. Where assessed_pct is low the figures describe only the part without haze.

Run from the repository root after scripts/health_model.py:
    python scripts/health_maps.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import joblib
import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import BANDS, SEASONS, load_blocks
from mangrove.evolution import grouped, ha, pct, write_table
from mangrove.grid import BLOCK
from mangrove.health import GROUPS, HEALTH_INDICES, block, health_path, index_values, mhi, undark

NONE = -32768
POOR = -1.5  # spreads
STEP = 2.0  # spreads of the change in the region
BOOTSTRAP = 2000
SEED = 2020
WORKERS = min(4, os.cpu_count() or 1)


def write(path, bands, where):
    """Four-band GeoTIFF of a block, under another name first so that an interrupted run leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with rasterio.open(part, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=4, dtype="int16", crs=where.crs,
                       transform=where.transform(), nodata=NONE, compress="deflate", tiled=True, blockxsize=256,
                       blockysize=256) as dst:
        dst.write(bands)
        for i, text in enumerate(("class, 1 the least green and moist", "probability of the class before the move of dark pixels, %",
                                  "anomaly x 100 against the typical canopy of the region", "Mangrove Health Index, 0-100"), 1):
            dst.set_band_description(i, text)
    part.replace(path)


def assess(row, bundle):
    """Writes a block's maps; returns, for each season, its sums: mangrove, assessed, one per class, anomaly, poor,
    MHI, and against the season before: pixels in both, change, worse, better."""
    mangrove, seen, x = block(row["block_id"])
    ref, model = bundle["references"][row["region"]], bundle["classes"]
    k, before, out, nir = len(model.order), None, [], BANDS.index("nir")
    for t, s in enumerate(SEASONS):
        bands, here = np.full((4, BLOCK, BLOCK), NONE, "int16"), seen[t].copy()
        v = ref.indices(x[t][:, here], t)
        fine = np.isfinite(v).all(0)
        here[here], v = fine, v[:, fine]
        a = np.full(here.shape, np.nan)
        sums = np.zeros(k + 9)
        sums[0], sums[1] = mangrove[t].sum(), here.sum()
        if here.any():
            cls, p = model.predict(v)
            cls = undark(cls, x[t][nir][here] * ref.gain[t][nir])
            a[here], index = ref.anomaly(v), mhi(index_values(x[t][:, here]))
            bands[:, here] = np.round([cls, 100 * p, 100 * a[here], index])
            sums[2:k + 2] = np.bincount(cls, minlength=k + 1)[1:]
            sums[k + 2:k + 5] = a[here].sum(), (a[here] <= POOR).sum(), index.sum()
        if before is not None:
            both = np.isfinite(a) & np.isfinite(before)
            d = ref.change(before[both], a[both], t)
            sums[k + 5:] = d.size, d.sum(), (d <= -STEP).sum(), (d >= STEP).sum()
        before = a
        write(health_path(s, row["block_id"]), bands, row["block"])
        out.append(sums)
    return np.array(out)


def mean(total, over):
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / over


def interval(spread, members):
    """95 % interval of a resampled figure; empty with one block."""
    spread = spread[np.isfinite(spread)]
    if not spread.size or len(members) < 2:
        return float("nan"), float("nan")
    return tuple(float(p) for p in np.percentile(spread, [2.5, 97.5]))


def zone_rows(blocks, sums, k):
    rng, rows = np.random.default_rng(SEED), []
    for region, zone, split, members in grouped(blocks):
        per_block = np.array([sums[r["block_id"]] for r in members])  # blocks x seasons x sums
        pick = rng.integers(0, len(members), (BOOTSTRAP, len(members)))
        for t, s in enumerate(SEASONS):
            v = per_block[:, t].sum(0)
            again = per_block[pick, t].sum(1)
            row = {"region": region, "zone": zone, "split": split, "blocks": len(members), "season": s,
                   "mangrove_ha": ha(v[0]), "assessed_pct": pct(v[1], v[0]),
                   **{f"class_{c}_pct": pct(v[c + 1], v[1]) for c in range(1, k + 1)},
                   **{f"{g}_pct": pct(v[[c + 1 for c in cs]].sum(), v[1]) for g, cs in GROUPS.items()}}
            low, high = interval(mean(100 * again[:, [c + 1 for c in GROUPS["dense"]]].sum(1), again[:, 1]), members)
            row.update(dense_low=low, dense_high=high)
            for name, i, over in (("anomaly", k + 2, 1), ("change", k + 6, k + 5)):
                low, high = interval(mean(again[:, i], again[:, over]), members)
                row.update({name: float(mean(v[i], v[over])), f"{name}_low": low, f"{name}_high": high})
            row.update(poor_pct=pct(v[k + 3], v[1]), worse_pct=pct(v[k + 7], v[k + 5]),
                       better_pct=pct(v[k + 8], v[k + 5]), mhi=float(mean(v[k + 4], v[1])))
            rows.append(row)
    return rows


def main():
    path = paths.MODELS / "health.joblib"
    if not path.exists():
        raise SystemExit("No models/health.joblib: run scripts/health_model.py first")
    bundle = joblib.load(path)
    if tuple(bundle["indices"]) != HEALTH_INDICES or tuple(bundle["seasons"]) != SEASONS:
        raise SystemExit("models/health.joblib was made with other indices or seasons: run scripts/health_model.py")
    k = len(bundle["classes"].order)
    if sorted(c for cs in GROUPS.values() for c in cs) != list(range(1, k + 1)):
        raise SystemExit(f"mangrove.health.GROUPS does not fit the {k} classes of the model: update it")
    blocks = load_blocks()
    with ProcessPoolExecutor(WORKERS) as pool:
        sums = dict(zip((r["block_id"] for r in blocks), pool.map(partial(assess, bundle=bundle), blocks)))
    rows = zone_rows(blocks, sums, k)
    write_table("health_by_zone.csv", rows)
    for r in rows:
        if r["zone"] != "Total":
            print(f"   {r['zone']} ({r['split']}) {r['season']}: {r['mangrove_ha']:,} ha, {r['assessed_pct']} % seen, "
                  f"anomaly {r['anomaly']:+.2f} ({r['anomaly_low']:+.2f} to {r['anomaly_high']:+.2f}), "
                  f"{r['dense_pct']} % dense")
    print(f"Done: {len(blocks)} blocks x {len(SEASONS)} seasons")


if __name__ == "__main__":
    main()
