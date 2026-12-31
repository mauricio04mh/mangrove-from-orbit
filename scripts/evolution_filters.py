"""Evolution, step 3: filters of false changes, chosen on the train and val zones and scored on all.

The raw change of step 2 is mostly noise: ~29,000 ha change where GMW sees none. This tries the two filters of the
plan (mangrove.change), on the U-Net's maps with the thresholds of each version of step 2
(reports/tables/evolution_thresholds.csv: fixed, calibrated, regional):
  margin  a change only when the probability is clear on both sides of it, |L| >= delta in log-odds against the
          season's threshold, for each delta of DELTAS (0 is no filter)
  hmm     the states of a hidden Markov model decoded with Viterbi over the three seasons, which changes state from
          one season to the next with probability eps, for each eps of EPSILONS (0.5 is no filter)
  hmm_haze  the same, with no evidence from a season where the pixel looks hazy or cloudy (mangrove.evolution.hazy):
          its state there comes from the other seasons

Choice. For each version and filter, the parameter is the one whose change from 2017-18 to 2024-25 agrees best with
GMW's from 2018 to 2025 on the train and val zones, by F1 of the changed pixels (mangrove.change.change_f1: a gain
matching a gain, a loss a loss). The recommended combination is chosen among the calibrated versions (RECOMMEND_FROM;
fixed stays as the reference that shows the drift of step 1 left in), by that F1 to two decimals (differences in the
third decimal are not differences), and on a tie by region_gap: the mean over the regions of how far the net change
of its train and val zones is from GMW's. Region by region, because the drift differs between them (step 2) and the
plan summarizes by region: pooled over both regions, errors of opposite sign cancel out. The test zones take no
part in the choice, so their rows score it on ground it never saw. GMW's own change is in part noise (step 1), so the
F1 stays low even for a good map; it is a ranking, not an accuracy. The net trend by zone, and how near Zapata (the
control, −0.2 % in GMW) stays to stable, are the checks the plan asks for.

Writes in reports/tables:
  evolution_filters.csv  per version, filter, parameter, pair of seasons, and zone and split (with a total by
                         region and in all): the columns of evolution_change.csv, the F1 of the change against
                         GMW's, and chosen (1 on the rows of the parameter chosen for that version and filter)
  evolution_choice.csv   per version and filter, the parameter chosen and, on train and val, its change F1, net
                         change, region_gap and change where GMW has none; recommended is 1 on the best

Run from the repository root after scripts/evolution_change.py:
    python scripts/evolution_filters.py
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from mangrove import paths
from mangrove.change import change_f1, counts, evidence, margin, viterbi
from mangrove.dataset import SEASONS, load_blocks
from mangrove.evolution import GMW_OF, MODEL, check_maps, grouped, ha, hazy, load, pct, sum_of, write_table

SEASON_PAIRS = (("2017-18", "2019-20"), ("2019-20", "2024-25"), ("2017-18", "2024-25"))
FIRST_LAST = SEASON_PAIRS[-1]
VERSIONS = ("fixed", "calibrated", "regional")
DELTAS = (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3)
EPSILONS = (0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005, 0.001)
FILTERS = {"margin": (margin, DELTAS, False), "hmm": (viterbi, EPSILONS, False), "hmm_haze": (viterbi, EPSILONS, True)}
CHOICE_SPLITS = ("train", "val")
RECOMMEND_FROM = ("calibrated", "regional")
WORKERS = min(8, os.cpu_count() or 1)


def read_thresholds(regions):
    """{(version, region): {season: threshold}} from evolution_thresholds.csv; a blank region is for all."""
    path = paths.TABLES / "evolution_thresholds.csv"
    if not path.exists():
        raise SystemExit("No reports/tables/evolution_thresholds.csv: run scripts/evolution_change.py first")
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for g in (regions if not r["region"] else [r["region"]]):
                out.setdefault((r["version"], g), {})[r["season"]] = int(r["threshold"])
    return out


def tally(block_id, region, thresholds):
    """Per version, filter, parameter and pair of seasons, mangrove.change.counts of a block."""
    comparable, prob, gmw = load(block_id)
    keep = comparable.ravel()
    p = [prob[MODEL, s].ravel()[keep] for s in SEASONS]
    g = {s: gmw[GMW_OF[s]].ravel()[keep] for s in SEASONS}
    unseen = np.stack([hazy(block_id, s).ravel()[keep] for s in SEASONS])
    every = np.ones(keep.sum(), bool)
    out = {}
    for v in VERSIONS:
        t = [thresholds[v, region][s] for s in SEASONS]
        L = {False: evidence(p, t), True: evidence(p, t, unseen)}
        for name, (decode, params, haze) in FILTERS.items():
            for param in params:
                state = dict(zip(SEASONS, decode(L[haze], param)))
                for a, b in SEASON_PAIRS:
                    out[v, name, param, a, b] = counts(state[a], state[b], g[a], g[b], every)
    return out


def row(c):
    stable, gain, loss, gain_ok, loss_ok, g_stable, g_gain, g_loss, false = c
    return {"from_ha": ha(stable + loss), "to_ha": ha(stable + gain), "stable_ha": ha(stable), "gain_ha": ha(gain),
            "loss_ha": ha(loss), "net_pct": pct(gain - loss, stable + loss), "gmw_gain_ha": ha(g_gain),
            "gmw_loss_ha": ha(g_loss), "gmw_net_pct": pct(g_gain - g_loss, g_stable + g_loss),
            "gain_in_gmw_pct": pct(gain_ok, gain), "gmw_gain_found_pct": pct(gain_ok, g_gain),
            "loss_in_gmw_pct": pct(loss_ok, loss), "gmw_loss_found_pct": pct(loss_ok, g_loss),
            "change_on_gmw_stable_ha": ha(false), "change_f1": round(float(change_f1(c)), 4)}


def main():
    blocks = load_blocks()
    check_maps(blocks)
    regions = list(dict.fromkeys(r["region"] for r in blocks))
    thresholds = read_thresholds(regions)
    print(f"Filters of false change on the {MODEL} maps of {len(blocks)} blocks", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        tallies = dict(zip((r["block_id"] for r in blocks),
                           pool.map(partial(tally, thresholds=thresholds), (r["block_id"] for r in blocks),
                                    (r["region"] for r in blocks))))

    choice_ids = [r["block_id"] for r in blocks if r["split"] in CHOICE_SPLITS]
    choice = []
    for v in VERSIONS:
        for name, (_, params, _) in FILTERS.items():
            scored = [(change_f1(sum_of(tallies, choice_ids, (v, name, param, *FIRST_LAST))), param)
                      for param in params]
            f1, param = max(scored, key=lambda x: x[0])
            c = row(sum_of(tallies, choice_ids, (v, name, param, *FIRST_LAST)))
            gaps = []
            for region in regions:
                ids = [r["block_id"] for r in blocks if r["split"] in CHOICE_SPLITS and r["region"] == region]
                g = row(sum_of(tallies, ids, (v, name, param, *FIRST_LAST)))
                gaps.append(abs(g["net_pct"] - g["gmw_net_pct"]))
            choice.append({"version": v, "filter": name, "param": param, "change_f1": round(float(f1), 4),
                           "region_gap": round(float(np.mean(gaps)), 2),
                           "net_pct": c["net_pct"], "gmw_net_pct": c["gmw_net_pct"], "gain_ha": c["gain_ha"],
                           "loss_ha": c["loss_ha"], "change_on_gmw_stable_ha": c["change_on_gmw_stable_ha"]})
    best = max((r for r in choice if r["version"] in RECOMMEND_FROM),
               key=lambda r: (round(r["change_f1"], 2), -r["region_gap"]))
    for r in choice:
        r["recommended"] = int(r is best)
    write_table("evolution_choice.csv", choice)
    chosen = {(r["version"], r["filter"]): r["param"] for r in choice}

    rows = []
    for region, zone, split, members in grouped(blocks):
        ids = [r["block_id"] for r in members]
        for v in VERSIONS:
            for name, (_, params, _) in FILTERS.items():
                for param in params:
                    for a, b in SEASON_PAIRS:
                        rows.append({"region": region, "zone": zone, "split": split, "blocks": len(ids),
                                     "version": v, "filter": name, "param": param, "from": a, "to": b,
                                     **row(sum_of(tallies, ids, (v, name, param, a, b))),
                                     "chosen": int(chosen[v, name] == param)})
    write_table("evolution_filters.csv", rows)

    print(f"   chosen on {', '.join(CHOICE_SPLITS)} ({len(choice_ids)} blocks), {FIRST_LAST[0]} to {FIRST_LAST[1]}:")
    for r in choice:
        print(f"   {r['version']:<10} {r['filter']:<6} {r['param']:<6}: change F1 {r['change_f1']:.3f}, net "
              f"{r['net_pct']:+.1f} % (GMW {r['gmw_net_pct']:+.1f} %), gain {r['gain_ha']:,} ha, loss "
              f"{r['loss_ha']:,} ha, region gap {r['region_gap']:.2f}, change where GMW has none {r['change_on_gmw_stable_ha']:,} ha"
              + ("  <- recommended" if r["recommended"] else ""))
    print(f"   {best['version']} {best['filter']} {best['param']}, {FIRST_LAST[0]} to {FIRST_LAST[1]}, by zone:")
    for r in rows:
        if ((r["version"], r["filter"], r["param"]) == (best["version"], best["filter"], best["param"])
                and (r["from"], r["to"]) == FIRST_LAST):
            print(f"   {(r['zone'] if r['zone'] != 'Total' else 'Total ' + (r['region'] or 'all'))[:45]:<45} "
                  f"{r['split']:<6} net {r['net_pct']:+.1f} % (GMW {r['gmw_net_pct']:+.1f} %), gain "
                  f"{r['gain_ha']:,}, loss {r['loss_ha']:,}, change F1 {r['change_f1']:.3f}")


if __name__ == "__main__":
    main()
