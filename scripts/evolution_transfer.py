"""Evolution, step 1: temporal transfer of the mangrove maps, and the change that GMW v4.1 sees.

Before measuring change with a model's maps, this checks that the maps of every season are as good as the one of the
season the model learnt from. Each season's map is compared, pixel by pixel, with GMW v4.1 of its year (GMW_OF):
GMW is made the same way every year, so if a model maps 2024-25 worse than 2019-20 against it, the difference is the
model's, not the mangrove's. Both models are scored, the U-Net (stage 4) and the Random Forest (stage 3), from the
maps of scripts/unet_predict.py and scripts/rf_predict.py for every season of SEASONS.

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
model's (77 % for the U-Net, 25 % for the forest), part of the difference between seasons is a shift of the
probabilities as a whole. It is chosen against the very GMW it is scored on, so best_iou is a ceiling, not a score;
the forest's is computed without its 3 x 3 majority filter.

Comparable pixels, as in scripts/rf_test.py's rf_area_by_season.csv: counted once (mangrove.dataset.counted), with
inputs in every season for both models and at least MIN_CLEAR clear dates in the composite of every season. Every
row uses the same pixels, so seasons, models and GMW years compare directly.

GMW is a map, not the ground: an IoU against GMW measures agreement, and GMW has its own errors, also between years.
The train and val zones are where the models learnt or were tuned on 2019-20, so there a loss of IoU in another
season measures the transfer in time alone; the test zones add transfer in space.

Run from the repository root after mapping every season with both models:
    python scripts/evolution_transfer.py
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import IGNORE, SEASONS, counted, load_blocks
from mangrove.metrics import confusion, scores, sweep

MODELS = ("unet", "rf")
GMW_OF = {"2017-18": "gmw_2018", "2019-20": "gmw_2020", "2024-25": "gmw_2025"}
GMW_LAYERS = tuple(GMW_OF.values())
PAIRS = (("gmw_2018", "gmw_2020"), ("gmw_2020", "gmw_2025"), ("gmw_2018", "gmw_2025"))
THRESHOLDS = np.arange(1, 101)  # percent, as band 1 of the maps stores the probability
NONE = 255  # no input
MIN_CLEAR = 2
PIXEL_HA = 0.01
BOOTSTRAP = 2000
SEED = 2020
WORKERS = min(8, os.cpu_count() or 1)


def read_band(path, band):
    with rasterio.open(path) as src:
        return src.read(band)


def model_tag(model, season, block_id):
    with rasterio.open(paths.prediction_path(model, season, block_id)) as src:
        return src.tags().get("model")


def tally(block_id):
    """Counts of one block over its comparable pixels: the number of comparable and counted pixels; for each model
    and season the confusion of its map against GMW of the year, the sweep of its probability over THRESHOLDS, and
    [mapped, stable mangrove mapped, stable non-mangrove mapped]; and for GMW the mangrove of each year and
    [stable, gained, lost] of each of PAIRS."""
    comparable = counted(block_id).copy()
    prob, mapped = {}, {}
    for model in MODELS:
        for s in SEASONS:
            path = paths.prediction_path(model, s, block_id)
            prob[model, s], mapped[model, s] = read_band(path, 1), read_band(path, 2)
            comparable &= prob[model, s] != NONE
    for s in SEASONS:
        with rasterio.open(paths.composite_path(s, block_id)) as src:
            comparable &= src.read(src.descriptions.index("clear_dates") + 1) >= MIN_CLEAR
    gmw = {layer: read_band(paths.label_path(layer, block_id), 1) == 1 for layer in GMW_LAYERS}
    stable_m = comparable & gmw["gmw_2018"] & gmw["gmw_2020"] & gmw["gmw_2025"]
    stable_n = comparable & ~gmw["gmw_2018"] & ~gmw["gmw_2020"] & ~gmw["gmw_2025"]

    out = {"pixels": np.array([comparable.sum(), counted(block_id).sum()])}
    for (model, s), m in mapped.items():
        label = np.where(comparable, gmw[GMW_OF[s]], IGNORE).astype("uint8")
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


def grouped(blocks):
    """(region, zone, split, blocks) by zone and split, in the order of blocks.csv, then by region and in all."""
    groups = [*dict.fromkeys((r["region"], r["zone"], r["split"]) for r in blocks),
              *((region, "Total", "") for region in dict.fromkeys(r["region"] for r in blocks)), ("", "Total", "")]
    return [(region, zone, split, [r for r in blocks if region in (r["region"], "") and
                                   (zone == "Total" or (r["zone"], r["split"]) == (zone, split))])
            for region, zone, split in groups]


def pct(a, b):
    return round(100 * float(a) / float(b), 1) if b else float("nan")


def transfer_rows(blocks, tallies, rng):
    rows = []
    for region, zone, split, members in grouped(blocks):
        ids = [r["block_id"] for r in members]
        pick = rng.integers(0, len(ids), (BOOTSTRAP, len(ids)))
        stable_m = sum(tallies[b]["stable"][0] for b in ids)
        for model in MODELS:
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


def write(name, rows):
    """A table of reports/tables, with 4 decimals."""
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def check_maps(blocks):
    """Exit unless both models have mapped every season of every block, each with a single model."""
    for model in MODELS:
        tags = set()
        for s in SEASONS:
            for r in blocks:
                if not paths.prediction_path(model, s, r["block_id"]).exists():
                    raise SystemExit(f"No {model} map of {r['block_id']} for {s}: run scripts/{model}_predict.py "
                                     f"--season {s} first")
                tags.add(model_tag(model, s, r["block_id"]))
        if len(tags) != 1:
            raise SystemExit(f"The {model} maps come from {len(tags)} different models: map every season again")


def main():
    blocks = load_blocks()
    check_maps(blocks)
    print(f"Temporal transfer of {', '.join(MODELS)} over {len(blocks)} blocks and {len(SEASONS)} seasons", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        tallies = dict(zip((r["block_id"] for r in blocks), pool.map(tally, (r["block_id"] for r in blocks))))
    transfer = transfer_rows(blocks, tallies, np.random.default_rng(SEED))
    write("evolution_transfer.csv", transfer)
    change = change_rows(blocks, tallies)
    write("evolution_gmw_change.csv", change)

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
