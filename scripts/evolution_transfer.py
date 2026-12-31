"""Evolution, step 1: temporal transfer of the mangrove maps, and the change that GMW v4.1 sees.

Before measuring change with a model's maps, this checks that the maps of every season are as good as the one of the
season the model learnt from. Each season's map is compared, pixel by pixel, with GMW v4.1 of its year (GMW_OF):
GMW is made the same way every year, so if a model maps 2024-25 worse than 2019-20 against it, the difference is the
model's, not the mangrove's. The U-Net (stage 4, scripts/unet_predict.py) is scored, and the Random Forest (stage 3,
scripts/rf_predict.py) beside it when it has mapped every season; the rest of stage 5 uses only the U-Net.

Writes in reports/tables:
  evolution_transfer.csv    by model, season, zone and split (with a total by region and in all), against GMW of the
                            season's year: IoU of mangrove with its 95 % interval, precision, recall, hectares mapped
                            and in GMW and their difference in percent; on the pixels GMW gives the same class in its
                            three years, the share of its stable mangrove the model maps (stable_recall_pct) and the
                            hectares of its stable non-mangrove the model maps as mangrove (stable_fp_ha); and the
                            probability threshold that would score best against GMW of that year in that group
                            (best_threshold, in percent) with its IoU (best_iou)
  evolution_gmw_change.csv  by zone and split, alike: hectares of mangrove in GMW 2018, 2020 and 2025, and between
                            each pair of years the hectares stable, gained and lost, and the net change in percent:
                            the trend that the change measured with the models' maps is compared with

Stable pixels. Where GMW says the same in 2018, 2020 and 2025, a model whose map of a season departs from it has
most likely changed its mind because of the composite, not because of the mangrove. A rise of stable_fp_ha in one
season, the same in every zone, is a bias of that season's composites; errors scattered without that pattern are
noise, which the filters of step 4 can remove pixel by pixel.

best_threshold says whether the season's map would match GMW with a different threshold: if it moves far from the
model's (for the U-Net 41 % on its calibrated scale, the 77 % of its raw one; 25 % for the forest), part of the
difference between seasons is a shift of the probabilities as a whole. It is chosen against the very GMW it is scored
on, so best_iou is a ceiling, not a score; the forest's is computed without its 3 x 3 majority filter.

Comparable pixels: mangrove.evolution's, set by the U-Net's maps. The forest is scored on those of them where it has
inputs in the season too (its inputs need a few more layers, so a handful fewer pixels).

GMW is a map, not the ground: an IoU against GMW measures agreement, and GMW has its own errors, also between years.
The train and val zones are where the models learnt or were tuned on 2019-20, so there a loss of IoU in another
season measures the transfer in time alone; the test zones add transfer in space.

Run from the repository root after mapping every season with the calibrated U-Net (and the Random Forest, to compare):
    python scripts/evolution_transfer.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from mangrove import paths
from mangrove.dataset import IGNORE, SEASONS, counted, load_blocks
from mangrove.evolution import (GMW_LAYERS, GMW_OF, MODEL, NONE, OTHER, PIXEL_HA, check_maps, grouped, load,
                                mapped_by, pct, read_band, write_table)
from mangrove.metrics import confusion, scores, sweep

PAIRS = (("gmw_2018", "gmw_2020"), ("gmw_2020", "gmw_2025"), ("gmw_2018", "gmw_2025"))
THRESHOLDS = np.arange(1, 101)  # percent, as band 1 of the maps stores the probability
BOOTSTRAP = 2000
SEED = 2020
WORKERS = min(8, os.cpu_count() or 1)


def tally(block_id, models):
    """Counts of one block over its comparable pixels: the number of comparable and counted pixels; for each model
    and season the confusion of its map against GMW of the year, the sweep of its probability over THRESHOLDS, and
    [mapped, stable mangrove mapped, stable non-mangrove mapped]; and for GMW the mangrove of each year and
    [stable, gained, lost] of each of PAIRS."""
    comparable, prob, gmw = load(block_id, models)
    mapped = {(model, s): read_band(paths.prediction_path(model, s, block_id), 2) for model, s in prob}
    stable_m = comparable & gmw["gmw_2018"] & gmw["gmw_2020"] & gmw["gmw_2025"]
    stable_n = comparable & ~gmw["gmw_2018"] & ~gmw["gmw_2020"] & ~gmw["gmw_2025"]

    out = {"pixels": np.array([comparable.sum(), counted(block_id).sum()])}
    for (model, s), m in mapped.items():
        label = np.where(comparable & (prob[model, s] != NONE), gmw[GMW_OF[s]], IGNORE).astype("uint8")
        yes = m == 1
        out[model, s, "conf"] = confusion(label, yes)
        out[model, s, "sweep"] = sweep(label, prob[model, s], THRESHOLDS)
        out[model, s, "stable"] = np.array([(comparable & yes).sum(), (stable_m & yes).sum(), (stable_n & yes).sum()])
    out["gmw"] = np.array([(comparable & gmw[layer]).sum() for layer in GMW_LAYERS])
    out["stable"] = np.array([stable_m.sum(), stable_n.sum()])
    for a, b in PAIRS:
        out[a, b] = np.array([(comparable & gmw[a] & gmw[b]).sum(), (comparable & ~gmw[a] & gmw[b]).sum(),
                              (comparable & gmw[a] & ~gmw[b]).sum()])
    return out


def transfer_rows(blocks, tallies, rng, models):
    rows = []
    for region, zone, split, members in grouped(blocks):
        ids = [r["block_id"] for r in members]
        pick = rng.integers(0, len(ids), (BOOTSTRAP, len(ids)))
        stable_m = sum(tallies[b]["stable"][0] for b in ids)
        for model in models:
            for s in SEASONS:
                counts = np.array([tallies[b][model, s, "conf"] for b in ids])
                total = counts.sum(0)
                sc = scores(total)
                low, high = np.nanpercentile(scores(counts[pick].sum(1))["iou"], [2.5, 97.5])
                mapped, map_stable_m, map_stable_n = sum(tallies[b][model, s, "stable"] for b in ids)
                gmw_px = total[2] + total[3]
                best = scores(sum(tallies[b][model, s, "sweep"] for b in ids))["iou"]
                i = int(np.nanargmax(best))
                rows.append({"region": region, "zone": zone, "split": split, "blocks": len(ids), "model": model,
                             "season": s, "gmw": GMW_OF[s], "iou": sc["iou"], "iou_low": float(low),
                             "iou_high": float(high), "precision": sc["precision"], "recall": sc["recall"],
                             "mapped_ha": round(float(mapped) * PIXEL_HA), "gmw_ha": round(float(gmw_px) * PIXEL_HA),
                             "area_diff_pct": pct(mapped - gmw_px, gmw_px),
                             "stable_recall_pct": pct(map_stable_m, stable_m),
                             "stable_fp_ha": round(float(map_stable_n) * PIXEL_HA),
                             "best_threshold": int(THRESHOLDS[i]), "best_iou": float(best[i])})
    return rows


def change_rows(blocks, tallies):
    rows = []
    for region, zone, split, members in grouped(blocks):
        ids = [r["block_id"] for r in members]
        px = sum(tallies[b]["pixels"] for b in ids)
        row = {"region": region, "zone": zone, "split": split, "blocks": len(ids), "comparable_pct": pct(*px)}
        row.update({f"{layer}_ha": round(float(v) * PIXEL_HA)
                    for layer, v in zip(GMW_LAYERS, sum(tallies[b]["gmw"] for b in ids))})
        for a, b in PAIRS:
            stable, gain, loss = sum(tallies[i][a, b] for i in ids)
            key = f"{a[4:]}_{b[4:]}"
            row.update({f"{key}_stable_ha": round(float(stable) * PIXEL_HA),
                        f"{key}_gain_ha": round(float(gain) * PIXEL_HA),
                        f"{key}_loss_ha": round(float(loss) * PIXEL_HA),
                        f"{key}_net_pct": pct(gain - loss, stable + loss)})
        rows.append(row)
    return rows


def main():
    blocks = load_blocks()
    check_maps(blocks)
    models = (MODEL, OTHER) if mapped_by(OTHER, blocks) else (MODEL,)
    print(f"Temporal transfer of {', '.join(models)} over {len(blocks)} blocks and {len(SEASONS)} seasons", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        tallies = dict(zip((r["block_id"] for r in blocks),
                           pool.map(partial(tally, models=models), (r["block_id"] for r in blocks))))
    transfer = transfer_rows(blocks, tallies, np.random.default_rng(SEED), models)
    write_table("evolution_transfer.csv", transfer)
    change = change_rows(blocks, tallies)
    write_table("evolution_gmw_change.csv", change)

    for r in transfer:
        if r["zone"] == "Total":
            print(f"   {r['region'] or 'All':<45} {r['model']:<4} {r['season']} vs {r['gmw']}: IoU {r['iou']:.3f} "
                  f"({r['iou_low']:.3f}-{r['iou_high']:.3f}), area {r['area_diff_pct']:+.1f} %, stable recall "
                  f"{r['stable_recall_pct']} %, stable FP {r['stable_fp_ha']:,} ha, best threshold "
                  f"{r['best_threshold']} % (IoU {r['best_iou']:.3f})")
    for r in change:
        if r["zone"] == "Total":
            print(f"   GMW {r['region'] or 'All'}: 2018 {r['gmw_2018_ha']:,} ha, 2025 {r['gmw_2025_ha']:,} ha; "
                  f"2018-2025 gain {r['2018_2025_gain_ha']:,} ha, loss {r['2018_2025_loss_ha']:,} ha, net "
                  f"{r['2018_2025_net_pct']:+.1f} %")


if __name__ == "__main__":
    main()
