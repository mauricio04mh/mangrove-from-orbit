"""Evolution: how much the result depends on the choices of step 3.

The 95 % intervals of scripts/evolution_maps.py cover how the net change varies from block to block, not how it would
change with another parameter or version. This decodes every block with the recommended combination and with its
neighbours (COMBINATIONS: the HMM's eps one step either side on the grid, one threshold per season instead of one per
region, and the HMM that ignores hazy seasons) and writes, for each, the net change of every pair of seasons by zone and
split (with a total by region and in all) with its 95 % interval and that of its difference from GMW's, as in
evolution_by_zone.csv. A conclusion that holds across the rows does not hang on the choice.

Writes reports/tables/evolution_sensitivity.csv. Run from the repository root after scripts/evolution_filters.py:
    python scripts/evolution_sensitivity.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from evolution_filters import SEASON_PAIRS, read_thresholds
from evolution_maps import BOOTSTRAP, SEED, decode, nets, recommended
from mangrove.change import counts
from mangrove.dataset import SEASONS, load_blocks
from mangrove.evolution import GMW_OF, check_maps, grouped, write_table

COMBINATIONS = (("regional", "hmm", 0.2), ("regional", "hmm", 0.3), ("regional", "hmm", 0.4),
                ("calibrated", "hmm", 0.3), ("regional", "hmm_haze", 0.3))
WORKERS = min(8, os.cpu_count() or 1)


def tally(block_id, region, thresholds, choice):
    comparable, state, gmw = decode(block_id, region, thresholds, choice)
    return {(a, b): counts(state[SEASONS.index(a)], state[SEASONS.index(b)], gmw[GMW_OF[a]], gmw[GMW_OF[b]],
                           comparable) for a, b in SEASON_PAIRS}


def main():
    blocks = load_blocks()
    check_maps(blocks)
    thresholds = read_thresholds(list(dict.fromkeys(r["region"] for r in blocks)))
    best = recommended()
    ids = [r["block_id"] for r in blocks]
    rows = []
    for choice in COMBINATIONS:
        print(f"   {' '.join(map(str, choice))}{' (recommended)' if choice == best else ''}", flush=True)
        with ProcessPoolExecutor(WORKERS) as pool:
            res = dict(zip(ids, pool.map(partial(tally, thresholds=thresholds, choice=choice), ids,
                                         (r["region"] for r in blocks))))
        rng = np.random.default_rng(SEED)
        for region, zone, split, members in grouped(blocks):
            member_ids = [r["block_id"] for r in members]
            pick = rng.integers(0, len(member_ids), (BOOTSTRAP, len(member_ids)))
            for a, b in SEASON_PAIRS:
                per_block = np.array([res[i][a, b] for i in member_ids], float)
                ours, theirs = nets(per_block[pick].sum(1))
                net, gmw = nets(per_block.sum(0))
                rows.append({"version": choice[0], "filter": choice[1], "param": choice[2],
                             "recommended": int(choice == best), "region": region, "zone": zone, "split": split,
                             "blocks": len(member_ids), "from": a, "to": b, "net_pct": round(float(net), 1),
                             "net_low": round(float(np.nanpercentile(ours, 2.5)), 1),
                             "net_high": round(float(np.nanpercentile(ours, 97.5)), 1),
                             "gmw_net_pct": round(float(gmw), 1),
                             "diff_low": round(float(np.nanpercentile(ours - theirs, 2.5)), 1),
                             "diff_high": round(float(np.nanpercentile(ours - theirs, 97.5)), 1)})
    write_table("evolution_sensitivity.csv", rows)
    for r in rows:
        if r["zone"] == "Total" and (r["from"], r["to"]) == (SEASONS[0], SEASONS[-1]):
            print(f"   {r['version']:<10} {r['filter']:<8} {r['param']:<4} {r['region'] or 'All':<42} net "
                  f"{r['net_pct']:+.1f} % ({r['net_low']:+.1f} to {r['net_high']:+.1f}), GMW {r['gmw_net_pct']:+.1f} %")


if __name__ == "__main__":
    main()
