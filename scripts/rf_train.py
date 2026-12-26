"""Random Forest training.

Tunes the Random Forest with spatial cross-validation over the four zones outside test, fits it on the whole train
sample and chooses its decision threshold on val, all on the samples of scripts/rf_samples.py: no block is read and
test is not used. Writes models/rf.joblib (not in git) and these tables in reports/tables:
  rf_grid.csv        each combination of hyperparameters and number of trees, with every feature: cross-validated
                     scores, IoU of each zone left out, mean size in nodes, and whether it is the chosen one
  rf_features.csv    the chosen hyperparameters with each set of FEATURE_SETS, cross-validated alike
  rf_threshold.csv   val scores of the final model at each threshold
  rf_val.csv         the final model on val, at its threshold and at 0.5, next to the baselines to beat: a threshold on
                     one index (MVI, NDVI) tuned on val
  rf_strata.csv      share of the val pixels of each stratum that the final model maps as mangrove: where it errs
  rf_importance.csv  importance of each feature of the final model: impurity (mean decrease in Gini over the train
                     sample) and permutation (drop of the val IoU when the feature is shuffled)

Spatial cross-validation. A forest is scored on a zone it never learnt from, in four folds: each train zone left out
in turn, the forest learning from the train sample of the other two and scored on the random sample of the zone left
out (zones.npz); and val, the forest learning from the whole train sample and scored on the val sample. Nearby pixels
look alike, so a forest scored on pixels of the zones it learnt from would look better than it is on a zone it has
never seen, which is what test and the rest of Cuba are. The four zones are two of each region (Zapata: Broa and val;
the north: Cayos and Gran Humedal), so neither region weighs more in the choices; with the three train zones alone,
two of them in the north, the choices fit the north and transfer worse to Zapata, where val and most of test lie.
The confusion of each zone is divided by its pixels, so that the zones weigh the same, and the four are summed at
each threshold of THRESHOLDS; the score is the IoU at the threshold where it is highest: one threshold for every
zone, as the map has.

Choices. The hyperparameters come first, with every feature (ALL_FEATURES): the smallest forest (fewest nodes:
lighter, and faster to map with) among the combinations of GRID and sizes of N_TREES whose IoU is within TOLERANCE of
the highest, as CART's one-standard-error rule picks the simplest tree. Trees are added with warm_start, so a forest
is grown once and scored at each size: scikit-learn grows the first 50 trees of a forest of 200 as a forest of 50.
Then, with those hyperparameters, the features: the set of FEATURE_SETS with the fewest features among those within
TOLERANCE of the highest IoU. The U-Net of stage 4 must use the same ones.

Final model and threshold. The forest is fitted again with what was chosen, on the whole train sample (it is the
forest of the val fold), and its threshold is the one with the highest IoU on the val sample. Half the train sample
is mangrove, so the probabilities are those of a world with as much mangrove as anything else; in val, as in Cuba,
mangrove is a few percent of the pixels, and the best threshold is not 0.5. The val scores are optimistic, because
val helped choose the hyperparameters and features and chose the threshold; test is scored once, by
scripts/rf_test.py.

Missing values. An index is undefined (NaN) where its denominator is 0, and ndvi_std where NDVI is; scikit-learn's
trees send them down the branch that suits them. The index baselines map them as no mangrove.

Run from the repository root after scripts/rf_samples.py; the cross-validation takes most of the time:
    python scripts/rf_train.py
"""
import csv
import itertools
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from mangrove import paths
from mangrove.dataset import BANDS
from mangrove.metrics import confusion, scores, sweep
from mangrove.rf import ALL_FEATURES, FEATURES, SPATIAL_FEATURES, features, mangrove_probability, sample_features

SEED = 2020
N_TREES = (50, 100, 200)
GRID = {"min_samples_leaf": (1, 5, 20), "max_features": ("sqrt", 0.5), "max_depth": (None, 15)}
THRESHOLDS = np.arange(1, 100) / 100
TOLERANCE = 0.002  # of IoU: on 1.5 million pixels, ~200,000 of them mangrove, the IoU has a standard error of ~0.001
SPATIAL_GROUPS = {"elevation": ("elevation",), "water": ("water_distance",), "texture": ("nir_std", "ndvi_std")}
FEATURE_SETS = {"bands": BANDS} | {
    "+".join(("spectral", *combo)): FEATURES + sum((SPATIAL_GROUPS[g] for g in combo), ())
    for k in range(len(SPATIAL_GROUPS) + 1) for combo in itertools.combinations(SPATIAL_GROUPS, k)}
BASELINES = ("mvi", "ndvi")
INDEX_CANDIDATES = 1001  # thresholds of an index baseline: quantiles of the index over the val sample
PERMUTATION_PIXELS = 200_000  # of the val sample
PERMUTATION_REPEATS = 5


def load(name):
    """A sample of scripts/rf_samples.py: every feature (x, pixels x ALL_FEATURES), label, stratum, zone and bands."""
    with np.load(paths.RF_SAMPLES / f"{name}.npz") as f:
        if tuple(f["band_names"]) != BANDS or tuple(f["spatial_names"]) != SPATIAL_FEATURES:
            raise RuntimeError(f"the {name} sample holds {list(f['band_names'])} and {list(f['spatial_names'])}, not "
                               f"the inputs of mangrove.rf; run scripts/rf_samples.py again")
        return {"x": sample_features(f["bands"], f["spatial"], ALL_FEATURES), "bands": f["bands"],
                "label": f["label"], "stratum": f["stratum"], "strata": tuple(f["strata_names"]),
                "zone": f["block_zones"][f["block"]]}


def columns(names):
    return [ALL_FEATURES.index(n) for n in names]


def forest(params, n_trees, **kw):
    """An unfitted Random Forest with the seed of every run, on every core."""
    return RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=SEED, **params, **kw)


def tuned(label, score, thresholds):
    """Threshold of thresholds with the highest IoU of score >= threshold against label, its scores, and the
    confusion at every threshold."""
    counts = sweep(label, score, thresholds)
    k = int(np.nanargmax(scores(counts)["iou"]))
    return float(thresholds[k]), scores(counts[k]), counts


def folds(train, zones, val):
    """The folds of the cross-validation: (zone scored, train rows the forest learns from, sample of the zone)."""
    out = [(zone, train["zone"] != zone, {k: zones[k][zones["zone"] == zone] for k in ("x", "label")})
           for zone in sorted(set(train["zone"]))]
    return out + [(val["zone"][0], np.ones(len(train["label"]), bool), val)]


def cross_validate(train, zones, val, cols, params, sizes):
    """For each size of sizes, over the folds: the threshold with the highest IoU of the confusions of the zones
    scored, each divided by its pixels and then summed, the scores there, the IoU of each zone at it, and the mean
    number of nodes of the forests."""
    parts = folds(train, zones, val)
    counts = np.zeros((len(sizes), len(parts), len(THRESHOLDS), 4))
    nodes = np.zeros(len(sizes))
    for z, (_, fit, held) in enumerate(parts):
        x, y = np.ascontiguousarray(train["x"][fit][:, cols]), train["label"][fit]
        x_held = np.ascontiguousarray(held["x"][:, cols])
        model = forest(params, sizes[0], warm_start=True)
        for k, n in enumerate(sizes):
            model.set_params(n_estimators=n).fit(x, y)
            counts[k, z] = sweep(held["label"], mangrove_probability(model, x_held), THRESHOLDS) / len(held["label"])
            nodes[k] += sum(e.tree_.node_count for e in model.estimators_) / len(parts)
        del model
    out = []
    for k in range(len(sizes)):
        t = int(np.nanargmax(scores(counts[k].sum(0))["iou"]))
        out.append({"threshold": float(THRESHOLDS[t]), **scores(counts[k].sum(0)[t]),
                    **{f"iou {zone}": scores(counts[k, z, t])["iou"] for z, (zone, _, _) in enumerate(parts)},
                    "nodes": round(nodes[k])})
    return out


def choose(rows, key):
    """Marks chosen = 1 in the row with the lowest key among those within TOLERANCE of the highest IoU."""
    best = max(r["iou"] for r in rows)
    pick = min((r for r in rows if r["iou"] >= best - TOLERANCE), key=key)
    pick["chosen"] = 1
    return pick


def grid(train, zones, val):
    """rf_grid.csv rows: each combination of GRID and size of N_TREES, cross-validated with every feature."""
    rows, cols = [], columns(ALL_FEATURES)
    for values in itertools.product(*GRID.values()):
        params, start = dict(zip(GRID, values)), time.perf_counter()
        for n, r in zip(N_TREES, cross_validate(train, zones, val, cols, params, N_TREES)):
            rows.append({"n_estimators": n, **params, **r, "chosen": 0})
        print(f"   {', '.join(f'{k} {v}' for k, v in params.items())}: IoU "
              + ", ".join(f"{r['iou']:.4f} ({r['n_estimators']} trees, threshold {r['threshold']:.2f})"
                          for r in rows[-len(N_TREES):])
              + f"; {time.perf_counter() - start:.0f} s", flush=True)
    choose(rows, key=lambda r: r["nodes"])
    return rows


def feature_sets(train, zones, val, params, n_trees):
    """rf_features.csv rows: each set of FEATURE_SETS, cross-validated with the chosen hyperparameters."""
    rows = []
    for name, names in FEATURE_SETS.items():
        r = cross_validate(train, zones, val, columns(names), params, (n_trees,))[0]
        rows.append({"features": name, "n_features": len(names), **r, "chosen": 0})
        print(f"   {name} ({len(names)}): IoU {r['iou']:.4f} (threshold {r['threshold']:.2f}); "
              + ", ".join(f"{k[4:].split(':')[-1].strip()} {v:.3f}" for k, v in r.items() if k.startswith("iou ")),
              flush=True)
    choose(rows, key=lambda r: (r["n_features"], -r["iou"]))
    return rows


def index_baseline(bands, label, name):
    """Threshold on one index with the highest val IoU, and its scores. NaN counts as no mangrove."""
    score = features(bands.T, (name,))[0]
    finite = np.isfinite(score)
    candidates = np.unique(np.quantile(score[finite], np.linspace(0, 1, INDEX_CANDIDATES)).astype(score.dtype))
    threshold, s, _ = tuned(label, np.where(finite, score, -np.inf), candidates)
    return threshold, s


def strata(val, mapped):
    """rf_strata.csv rows: pixels of each stratum in the val sample and the share mapped as mangrove."""
    wrong = mapped & (val["label"] == 0)
    return [{"stratum": name, "pixels": int((val["stratum"] == s).sum()),
             "mapped_as_mangrove": float(mapped[val["stratum"] == s].mean()),
             "share_of_false_positives": float(wrong[val["stratum"] == s].sum() / max(wrong.sum(), 1))}
            for s, name in enumerate(val["strata"])]


def importances(model, names, x_val, y_val, threshold):
    """rf_importance.csv rows, highest permutation importance first."""
    pick = np.random.default_rng(SEED).choice(len(y_val), min(PERMUTATION_PIXELS, len(y_val)), replace=False)

    def iou(estimator, x, y):
        return scores(confusion(y, mangrove_probability(estimator, x) >= threshold))["iou"]

    perm = permutation_importance(model, x_val[pick], y_val[pick], scoring=iou, n_repeats=PERMUTATION_REPEATS,
                                  random_state=SEED)
    rows = [{"feature": name, "impurity": float(model.feature_importances_[k]),
             "permutation": float(perm.importances_mean[k]), "permutation_std": float(perm.importances_std[k])}
            for k, name in enumerate(names)]
    return sorted(rows, key=lambda r: -r["permutation"])


def write(name, rows):
    """A table of reports/tables, with 4 decimals (max_depth None, no limit, is written as None)."""
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else str(v) if v is None else v for k, v in r.items()}
                    for r in rows)


def save(path, obj):
    """joblib file written under another name first, so that an interrupted run leaves no partial file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    joblib.dump(obj, part, compress=3)
    part.replace(path)


def main():
    train, zones, val = load("train"), load("zones"), load("val")
    print(f"Random Forest on {len(train['label']):,} train pixels ({train['label'].mean():.0%} mangrove), "
          f"cross-validated on {len(zones['label']):,} pixels of the {len(set(zones['zone']))} train zones "
          f"({zones['label'].mean():.1%} mangrove) and {len(val['label']):,} val pixels ({val['label'].mean():.1%} "
          f"mangrove), which also give the threshold", flush=True)

    print(f"1/4 Hyperparameters: {len(list(itertools.product(*GRID.values())))} combinations, "
          f"{', '.join(map(str, N_TREES))} trees, {len(ALL_FEATURES)} features", flush=True)
    rows = grid(train, zones, val)
    write("rf_grid.csv", rows)
    chosen = next(r for r in rows if r["chosen"])
    params, n_trees = {k: chosen[k] for k in GRID}, chosen["n_estimators"]
    print(f"   chosen, the smallest forest within {TOLERANCE} of the highest IoU ({max(r['iou'] for r in rows):.4f}): "
          f"{n_trees} trees, {', '.join(f'{k} {v}' for k, v in params.items())}, IoU {chosen['iou']:.4f}", flush=True)

    print(f"2/4 Features: {len(FEATURE_SETS)} sets", flush=True)
    rows = feature_sets(train, zones, val, params, n_trees)
    write("rf_features.csv", rows)
    picked = next(r for r in rows if r["chosen"])
    names, cols = FEATURE_SETS[picked["features"]], columns(FEATURE_SETS[picked["features"]])
    print(f"   chosen, the fewest features within {TOLERANCE} of the highest IoU ({max(r['iou'] for r in rows):.4f}): "
          f"{picked['features']}, IoU {picked['iou']:.4f}", flush=True)

    print("3/4 Final model and threshold", flush=True)
    model = forest(params, n_trees).fit(np.ascontiguousarray(train["x"][:, cols]), train["label"])
    x_val = np.ascontiguousarray(val["x"][:, cols])
    prob = mangrove_probability(model, x_val)
    threshold, s, counts = tuned(val["label"], prob, THRESHOLDS)
    at_half = scores(confusion(val["label"], prob >= 0.5))
    write("rf_threshold.csv", [{"threshold": float(t), **{k: float(v[i]) for k, v in scores(counts).items()}}
                               for i, t in enumerate(THRESHOLDS)])
    baselines = {name: index_baseline(val["bands"], val["label"], name) for name in BASELINES}
    write("rf_val.csv", [{"method": "rf", "threshold": threshold, **s}, {"method": "rf", "threshold": 0.5, **at_half},
                         *({"method": name, "threshold": t, **b} for name, (t, b) in baselines.items())])
    write("rf_strata.csv", strata(val, prob >= threshold))
    print(f"   threshold {threshold:.2f} (cross-validation: {picked['threshold']:.2f}): val IoU {s['iou']:.4f}, "
          f"precision {s['precision']:.4f}, recall {s['recall']:.4f} (at 0.5: IoU {at_half['iou']:.4f}); baselines "
          + ", ".join(f"{name} >= {t:.4g} IoU {b['iou']:.4f}" for name, (t, b) in baselines.items()), flush=True)

    print("4/4 Importance", flush=True)
    importance = importances(model, names, x_val, val["label"], threshold)
    write("rf_importance.csv", importance)
    print("   permutation: " + ", ".join(f"{r['feature']} {r['permutation']:.4f}" for r in importance[:6]), flush=True)

    save(paths.MODELS / "rf.joblib", {
        "model": model, "features": names, "threshold": threshold, "params": {"n_estimators": n_trees, **params},
        "seed": SEED, "cross_validation": {"grid": chosen, "features": picked}, "val": s,
        "baselines": {name: t for name, (t, _) in baselines.items()}, "sklearn": sklearn.__version__})
    print(f"Saved models/rf.joblib ({(paths.MODELS / 'rf.joblib').stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
