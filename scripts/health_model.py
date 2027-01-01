"""Health, step 1: what is normal in each region and season, and the classes of canopy state.

Draws SHARE of the mangrove pixels of every block, the same share everywhere so that each hectare weighs the same,
and with them (mangrove.health):
  - the normal values of each region in each season, from the mangrove that is stable and seen without haze in all,
    and the difference between images, from other vegetation;
  - the number of classes. For each k of KS a mixture is fitted on FIT pixels and again on REPEATS other draws. The
    fits that split the canopy alike whatever the draw are the ones worth naming: agreement is the mean adjusted Rand
    index between the first fit and the others on the same pixels. With this many pixels BIC goes on falling a
    little for every class added, so its minimum splits one canopy in two. Among the k with agreement of at least
    AGREEMENT, the fewest classes that reach ENOUGH of the fall of BIC from one class to its minimum are chosen; if
    none does, the k with the highest agreement. --classes sets the number by hand after looking at the table.
KS stops at 6: each class has to be named and checked by eye on 30 to 50 points.

Every split takes part: nothing is learnt from the labels here, and no score comes out of it.

Writes models/health.joblib (not in git) and in reports/tables:
  health_reference.csv  by region and season, the gain of each band, the median of each raw index in the stable
                        mangrove, and the usual change of a pixel's anomaly since the season before
  health_choice.csv     BIC and agreement of each k, and the chosen one
  health_classes.csv    each class: share of the mangrove and median of each index, as measured: what to name it by

Run from the repository root after scripts/evolution_maps.py:
    python scripts/health_model.py
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
from sklearn.metrics import adjusted_rand_score

from mangrove import paths
from mangrove.dataset import BANDS, SEASONS, load_blocks
from mangrove.evolution import write_table
from mangrove.health import (HEALTH_INDICES, block, change_path, control, fit_classes, fit_reference,
                             index_values)

SHARE = 0.05
MIN_STABLE = 1000  # sampled stable pixels a region needs
KS = (1, 2, 3, 4, 5, 6)  # 1 only as the start of the fall of BIC: never chosen
FIT = 40_000
REPEATS = 4
AGREEMENT = 0.8
ENOUGH = 0.95
SEED = 2020
WORKERS = min(4, os.cpu_count() or 1)


def draw(block_id):
    """(stable, [pixels of each season], control): sampled reflectances of the block's stable mangrove, seasons x bands x
    pixels, of all its mangrove seen in each season, bands x pixels, and of its control vegetation, as stable."""
    _, seen, x = block(block_id)
    chosen = np.random.default_rng([SEED, *block_id.encode()]).random(seen.shape[1:]) < SHARE
    return (x[:, :, seen.all(0) & chosen], [x[t][:, seen[t] & chosen] for t in range(len(SEASONS))],
            x[:, :, control(block_id, x) & chosen])


def choose(sample, rng, classes=None):
    """(Classes, health_choice.csv rows) from corrected indices, indices x pixels, with the number of classes given
    or, by default, chosen as the docstring of this script says."""
    def some():
        return sample[:, rng.choice(sample.shape[1], min(FIT, sample.shape[1]), replace=False)]

    first, others, judged = some(), [some() for _ in range(REPEATS)], some()
    fits, rows = {}, []
    for k in KS:
        fits[k] = fit_classes(first, k, SEED)
        mine = fits[k].predict(judged)[0]
        agreement = np.mean([adjusted_rand_score(mine, fit_classes(o, k, SEED + 1 + i).predict(judged)[0])
                             for i, o in enumerate(others)])
        rows.append({"classes": k, "bic": round(float(fits[k].mixture.bic(fits[k].components(first)))),
                     "agreement": float(agreement), "chosen": 0})
        print(f"   {k} classes: BIC {rows[-1]['bic']:,}, agreement {agreement:.2f}", flush=True)
    bic = [r["bic"] for r in rows]
    enough = bic[0] - ENOUGH * (bic[0] - min(bic))
    able = rows[1:]
    good = [r for r in able if r["agreement"] >= AGREEMENT and r["bic"] <= enough]
    if classes:
        best = next(r for r in able if r["classes"] == classes)
    elif good:
        best = good[0]
    else:
        best = max(able, key=lambda r: r["agreement"])
        print("   no k is both steady and enough: the canopy may be a continuum without clear classes")
    best["chosen"] = 1
    return fits[best["classes"]], rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classes", type=int, choices=KS[1:], help="number of classes, instead of choosing it")
    args = parser.parse_args()
    blocks = load_blocks()
    missing = [r["block_id"] for r in blocks if not change_path(r["block_id"]).exists()]
    missing += [f"{s}/{r['block_id']}" for s in SEASONS for r in blocks
                if not paths.composite_path(s, r["block_id"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} filtered maps or composites are missing ({', '.join(missing[:3])}...): run "
                         "scripts/evolution_maps.py and scripts/composites.py")
    print(f"1/2 Normal values, from {SHARE:.0%} of the mangrove of {len(blocks)} blocks", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        drawn = list(pool.map(draw, [r["block_id"] for r in blocks]))
    refs, rows, raw, moved = {}, [], [], []
    for region in dict.fromkeys(r["region"] for r in blocks):
        mine = [d for r, d in zip(blocks, drawn) if r["region"] == region]
        stable = np.concatenate([d[0] for d in mine], axis=2)
        if stable.shape[2] < MIN_STABLE:
            raise SystemExit(f"{region}: only {stable.shape[2]} sampled pixels of stable mangrove without haze")
        other = np.concatenate([d[2] for d in mine], axis=2)
        if other.shape[2] < MIN_STABLE:
            raise SystemExit(f"{region}: only {other.shape[2]} sampled pixels of other vegetation to compare images")
        ref = refs[region] = fit_reference(stable, other)
        for t, s in enumerate(SEASONS):
            medians = np.nanmedian(index_values(stable[t]), axis=1)
            rows.append({"region": region, "season": s, "stable_pixels": stable.shape[2],
                         "control_pixels": other.shape[2],
                         **{f"gain_{b}": float(g) for b, g in zip(BANDS, ref.gain[t])},
                         **{f"raw_{n}": float(m) for n, m in zip(HEALTH_INDICES, medians)},
                         "usual_change": float(ref.change_spread[t])})
            x = np.concatenate([d[1][t] for d in mine], axis=1)
            v = ref.indices(x, t)
            fine = np.isfinite(v).all(0)
            raw.append(index_values(x)[:, fine])
            moved.append(v[:, fine])
        print(f"   {region}: raw NDVI of the stable mangrove "
              + ", ".join(f"{r['season']} {r['raw_ndvi']:.2f}" for r in rows[-len(SEASONS):]))
    write_table("health_reference.csv", rows)

    print("2/2 Classes", flush=True)
    raw, moved = np.concatenate(raw, axis=1), np.concatenate(moved, axis=1)
    model, choice = choose(moved, np.random.default_rng(SEED), args.classes)
    write_table("health_choice.csv", choice)
    found = model.predict(moved)[0]
    table = []
    for c in range(1, len(model.order) + 1):
        mine = found == c
        table.append({"class": c, "share_pct": round(100 * float(mine.mean()), 1),
                      **{n: float(np.median(raw[i, mine])) if mine.any() else float("nan")
                         for i, n in enumerate(HEALTH_INDICES)}})
        print(f"   class {c}: {table[-1]['share_pct']} % of the mangrove, "
              + ", ".join(f"{n} {table[-1][n]:.2f}" for n in HEALTH_INDICES))
    write_table("health_classes.csv", table)
    paths.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"references": refs, "classes": model, "indices": HEALTH_INDICES, "seasons": SEASONS},
                paths.MODELS / "health.joblib")
    print(f"Done: {len(model.order)} classes")


if __name__ == "__main__":
    main()
