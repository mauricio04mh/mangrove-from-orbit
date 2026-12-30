"""Evolution, step 2: raw change of the mangrove between seasons, with one threshold or one per season.

Crosses the U-Net's maps of two seasons pixel by pixel into stable, gain (no mangrove, then mangrove) and loss
(mangrove, then no mangrove), for each pair of SEASON_PAIRS, and compares the change with GMW v4.1's between the
matching years. No filter of false changes yet (step 3): this is the change the maps give as they are, the baseline
that the filters must improve on.

Two versions of the maps (docs/evolution.md, step 1 explains why):
  fixed       the model's threshold (77 %) in every season, the maps of scripts/unet_predict.py as they are
  calibrated  a threshold per season, so that the mapped area on the calibration pixels is the same in every season
              as in 2019-20 with the model's threshold. The U-Net's probabilities rise as a whole from season to
              season (step 1); this takes that shift out before crossing the maps.
  regional    the same, with a threshold per season and region, calibrated on the train and val zones of the
              region: the shift is larger in Zapata than in the north, so one threshold for both leaves part of it

Calibration pixels: comparable pixels (mangrove.evolution) of the train and val blocks where GMW gives the same class in
2018, 2020 and 2025. Where GMW sees no change, the area mapped should not change either. The pixels where GMW sees
change are left out, and so are the test blocks, so the comparison of our change with GMW's in the test zones stays
independent of the calibration. 2019-20 keeps the model's threshold by construction, as the season it was tuned on.

Writes in reports/tables:
  evolution_thresholds.csv  per version, region (blank: both, one threshold for all) and season, the threshold
                            (percent) and the hectares it maps on the calibration pixels
  evolution_change.csv      per version, pair of seasons, and zone and split (with a total by region and in all):
                            hectares mapped in each season, stable, gained and lost, the net change in percent of the
                            first; GMW's gain, loss and net change between the matching years; how much of our gain
                            and loss GMW also sees (gain_in_gmw_pct, loss_in_gmw_pct) and how much of GMW's we find
                            (gmw_gain_found_pct, gmw_loss_found_pct); and the hectares we see change where GMW sees
                            none (change_on_gmw_stable_ha), the false change a filter should remove

GMW moves ~7 % of its own pixels between 2018 and 2025 with almost no net change (step 1), so a pixel-level match
with GMW's change is low even for a good map; the net trend by zone is the comparison the plan asks for.

Run from the repository root after scripts/evolution_transfer.py's maps exist (every season, both models):
    python scripts/evolution_change.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from mangrove.dataset import SEASON, SEASONS, load_blocks
from mangrove.evolution import GMW_OF, check_maps, grouped, ha, load, map_threshold, pct, sum_of, write_table

MODEL = "unet"
SEASON_PAIRS = (("2017-18", "2019-20"), ("2019-20", "2024-25"), ("2017-18", "2024-25"))
VERSIONS = ("fixed", "calibrated", "regional")
CALIBRATION_SPLITS = ("train", "val")
WORKERS = min(8, os.cpu_count() or 1)


def histograms(block_id):
    """Per season, the count of calibration pixels of a block at each probability, 0 to 100 percent."""
    comparable, prob, gmw = load(block_id)
    same = comparable & (gmw["gmw_2018"] == gmw["gmw_2020"]) & (gmw["gmw_2020"] == gmw["gmw_2025"])
    return {s: np.bincount(prob[MODEL, s][same], minlength=101) for s in SEASONS}


def calibrate(hist, model_threshold):
    """Per season, the threshold whose mapped area on the calibration pixels is nearest to that of SEASON with the
    model's threshold, and that area in pixels."""
    above = {s: h[::-1].cumsum()[::-1] for s, h in hist.items()}  # above[s][t]: pixels with probability >= t
    target = above[SEASON][model_threshold]
    out = {}
    for s in SEASONS:
        t = model_threshold if s == SEASON else int(np.argmin(np.abs(above[s][1:] - target))) + 1
        out[s] = (t, int(above[s][t]))
    return out


def tally(block_id, region, thresholds):
    """Per version and pair of seasons, the pixels of a block: stable mangrove, gain, loss, gain also in GMW, loss
    also in GMW, GMW stable mangrove, GMW gain, GMW loss, and change where GMW has none."""
    comparable, prob, gmw = load(block_id)
    out = {}
    for v in VERSIONS:
        m = {s: comparable & (prob[MODEL, s] >= thresholds[v, region][s]) for s in SEASONS}
        for a, b in SEASON_PAIRS:
            ga, gb = gmw[GMW_OF[a]], gmw[GMW_OF[b]]
            gain, loss = comparable & ~m[a] & m[b], comparable & m[a] & ~m[b]
            gmw_gain, gmw_loss = comparable & ~ga & gb, comparable & ga & ~gb
            out[v, a, b] = np.array([(m[a] & m[b]).sum(), gain.sum(), loss.sum(), (gain & gmw_gain).sum(),
                                     (loss & gmw_loss).sum(), (comparable & ga & gb).sum(), gmw_gain.sum(),
                                     gmw_loss.sum(), ((gain | loss) & comparable & (ga == gb)).sum()])
    return out


def change_rows(blocks, tallies):
    rows = []
    for region, zone, split, members in grouped(blocks):
        ids = [r["block_id"] for r in members]
        for v in VERSIONS:
            for a, b in SEASON_PAIRS:
                stable, gain, loss, gain_ok, loss_ok, g_stable, g_gain, g_loss, false = sum_of(tallies, ids, (v, a, b))
                rows.append({"region": region, "zone": zone, "split": split, "blocks": len(ids), "version": v,
                             "from": a, "to": b, "from_ha": ha(stable + loss), "to_ha": ha(stable + gain),
                             "stable_ha": ha(stable), "gain_ha": ha(gain), "loss_ha": ha(loss),
                             "net_pct": pct(gain - loss, stable + loss), "gmw_gain_ha": ha(g_gain),
                             "gmw_loss_ha": ha(g_loss), "gmw_net_pct": pct(g_gain - g_loss, g_stable + g_loss),
                             "gain_in_gmw_pct": pct(gain_ok, gain), "gmw_gain_found_pct": pct(gain_ok, g_gain),
                             "loss_in_gmw_pct": pct(loss_ok, loss), "gmw_loss_found_pct": pct(loss_ok, g_loss),
                             "change_on_gmw_stable_ha": ha(false)})
    return rows


def main():
    blocks = load_blocks()
    check_maps(blocks)
    model_threshold = map_threshold(MODEL, SEASON, blocks[0]["block_id"])
    regions = list(dict.fromkeys(r["region"] for r in blocks))
    calibration = {r["block_id"]: r["region"] for r in blocks if r["split"] in CALIBRATION_SPLITS}
    print(f"Change of the {MODEL} maps over {len(blocks)} blocks; thresholds calibrated on {len(calibration)} "
          f"blocks of {', '.join(CALIBRATION_SPLITS)}", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        hist = dict(zip(calibration, pool.map(histograms, calibration)))
    pooled = {"": {s: sum(h[s] for h in hist.values()) for s in SEASONS}}
    pooled.update({g: {s: sum(h[s] for b, h in hist.items() if calibration[b] == g) for s in SEASONS}
                   for g in regions})
    thresholds, table = {}, []
    for v in VERSIONS:
        for g in regions:
            pool_of = "" if v != "regional" else g
            t = ({s: model_threshold for s in SEASONS} if v == "fixed"
                 else {s: t for s, (t, _) in calibrate(pooled[pool_of], model_threshold).items()})
            thresholds[v, g] = t
            if v == "regional" or g == regions[0]:
                h = pooled[pool_of]
                table += [{"version": v, "region": pool_of, "season": s, "threshold": t[s],
                           "calibration_ha": ha(h[s][t[s]:].sum())} for s in SEASONS]
    write_table("evolution_thresholds.csv", table)
    for r in table:
        print(f"   {r['version']:<10} {r['region'] or 'all':<42} {r['season']}: {r['threshold']} % "
              f"({r['calibration_ha']:,} ha)")

    with ProcessPoolExecutor(WORKERS) as pool:
        tallies = dict(zip((r["block_id"] for r in blocks),
                           pool.map(partial(tally, thresholds=thresholds), (r["block_id"] for r in blocks),
                                    (r["region"] for r in blocks))))
    rows = change_rows(blocks, tallies)
    write_table("evolution_change.csv", rows)
    for r in rows:
        if r["zone"] == "Total" and (r["from"], r["to"]) == SEASON_PAIRS[-1]:
            print(f"   {r['region'] or 'All':<42} {r['version']:<10} {r['from']} to {r['to']}: {r['from_ha']:,} to "
                  f"{r['to_ha']:,} ha, gain {r['gain_ha']:,}, loss {r['loss_ha']:,}, net {r['net_pct']:+.1f} % "
                  f"(GMW {r['gmw_net_pct']:+.1f} %); change where GMW has none {r['change_on_gmw_stable_ha']:,} ha")


if __name__ == "__main__":
    main()
