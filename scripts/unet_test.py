"""U-Net vs Random Forest: paired comparison on test, and areas.

Scores the 2019-20 maps of scripts/unet_predict.py and scripts/rf_predict.py on the same test blocks and the same
labelled pixels, so the two models answer the one question stage 4 asks: does the U-Net beat the Random Forest.
Writes in reports/tables:
  unet_vs_rf_test.csv    scores over every labelled pixel of the test blocks, all of them and each test zone, for
                        both models
  unet_vs_rf_blocks.csv  confusion of each test block and model, for a closer look
  unet_vs_rf_diff.csv    IoU(unet) - IoU(rf), its 95 % interval and the share of the resamples where the U-Net wins,
                        for the same groups as unet_vs_rf_test.csv. The two models are scored on the same blocks, so
                        this is the honest way to ask which one wins -- not two separate intervals that happen to
                        overlap, which says less than it looks like it does
  unet_area_by_zone.csv  hectares of mangrove by zone and split, as scripts/rf_test.py's rf_area_by_zone.csv, but with
                        both models' maps next to each other: the U-Net's, the Random Forest's, the 2020 label (GMW
                        and WorldCover agree), GMW 2020, WorldCover 2020, either of them, and hectares without input
  unet_area_by_season.csv  hectares grouped alike, in each model's maps of every season of mangrove.dataset.SEASONS
                        and in GMW v4.1 of 2018, 2020 and 2025, over the pixels that can be compared: counted, with
                        input and at least MIN_CLEAR clear dates in the composite of every season
                        (docs/composites.md). Written only once both models have mapped every season
                        (scripts/unet_predict.py --season ..., scripts/rf_predict.py --season ...)

Test is scored once, after both models, their thresholds and the Random Forest's majority filter were chosen; nothing
here goes back into them. Each place counts once (mangrove.dataset.counted), as scripts/rf_test.py does.

Run from the repository root after scripts/unet_predict.py and scripts/rf_predict.py (both without --season, so the
2019-20 maps of the current models exist; with --season 2017-18 and --season 2024-25 too, for the season areas):
    python scripts/unet_test.py
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import SEASON, SEASONS, counted, load_blocks, read
from mangrove.metrics import confusion, scores

MODELS = ("unet", "rf")
SEED = 2020
BOOTSTRAP = 2000
NONE = 255  # no input
PIXEL_HA = 0.01
AREAS = ("unet", "rf", "label", "gmw", "worldcover", "any_map", "no_input")
GMW_LAYERS = ("gmw_2018", "gmw_2020", "gmw_2025")
SEASON_AREAS = (*(f"unet_{s}" for s in SEASONS), *(f"rf_{s}" for s in SEASONS), *GMW_LAYERS)
MIN_CLEAR = 2  # clear dates a pixel needs in every season to be compared
WORKERS = min(8, os.cpu_count() or 1)


def tally(block_id):
    """confusion(label, map) of each model on a test block, each place counted once. mangrove.dataset.read() gives
    the label 255 where the two label maps disagree, where an input is missing (as in each model's own map) and
    where the place is not counted (mangrove.dataset.counted), exactly as scripts/rf_test.py scores it."""
    label = read(block_id)[1]
    out = {}
    for model in MODELS:
        with rasterio.open(paths.prediction_path(model, SEASON, block_id)) as src:
            out[model] = confusion(label, src.read(2))
    return out


def mapped_with(model, season, blocks):
    for r in blocks:
        if not paths.prediction_path(model, season, r["block_id"]).exists():
            return False
    return True


def area_tally(block_id):
    """Counted pixels of each of AREAS in a block (reports/tables/unet_area_by_zone.csv's hectares)."""
    with rasterio.open(paths.prediction_path("unet", SEASON, block_id)) as src:
        unet = src.read(2)
    with rasterio.open(paths.prediction_path("rf", SEASON, block_id)) as src:
        rf = src.read(2)
    with rasterio.open(paths.label_path("2020", block_id)) as src:
        raw = src.read(1)  # 0 no mangrove, 1 both maps, 2 only GMW, 3 only WorldCover
    c = counted(block_id)
    return np.array([(c & (unet == 1)).sum(), (c & (rf == 1)).sum(), (c & (raw == 1)).sum(),
                     (c & ((raw == 1) | (raw == 2))).sum(), (c & ((raw == 1) | (raw == 3))).sum(),
                     (c & (raw >= 1)).sum(), (c & (unet == NONE)).sum()])


def season_tally(block_id):
    """Pixels of a block that can be compared (counted, mapped by both models and with MIN_CLEAR clear dates in
    every season), its counted pixels, and the comparable pixels of each of SEASON_AREAS."""
    comparable, maps = counted(block_id).copy(), []
    for model in ("unet", "rf"):
        for s in SEASONS:
            with rasterio.open(paths.prediction_path(model, s, block_id)) as src:
                m = src.read(2)
            with rasterio.open(paths.composite_path(s, block_id)) as src:
                clear = src.read(src.descriptions.index("clear_dates") + 1)
            comparable &= (m != NONE) & (clear >= MIN_CLEAR)
            maps.append(m == 1)
    for layer in GMW_LAYERS:
        with rasterio.open(paths.label_path(layer, block_id)) as src:
            maps.append(src.read(1) == 1)
    return np.array([comparable.sum(), counted(block_id).sum(), *((m & comparable).sum() for m in maps)])


def grouped(blocks):
    """(region, zone, split, blocks) by zone and split, in the order of blocks.csv, then by region and in all."""
    groups = [*dict.fromkeys((r["region"], r["zone"], r["split"]) for r in blocks),
              *((region, "Total", "") for region in dict.fromkeys(r["region"] for r in blocks)), ("", "Total", "")]
    return [(region, zone, split, [r for r in blocks if region in (r["region"], "") and
                                   (zone == "Total" or (r["zone"], r["split"]) == (zone, split))])
            for region, zone, split in groups]


def area_rows(blocks, area):
    """unet_area_by_zone.csv rows: hectares of AREAS by group of grouped()."""
    rows = []
    for region, zone, split, members in grouped(blocks):
        ha = sum(area[r["block_id"]] for r in members) * PIXEL_HA
        rows.append({"region": region, "zone": zone, "split": split, "blocks": len(members),
                     **{f"{a}_ha": round(float(h)) for a, h in zip(AREAS, ha)}})
    return rows


def season_rows(blocks, tallies):
    """unet_area_by_season.csv rows: comparable share and hectares of SEASON_AREAS by group of grouped()."""
    rows = []
    for region, zone, split, members in grouped(blocks):
        t = sum(tallies[r["block_id"]] for r in members)
        rows.append({"region": region, "zone": zone, "split": split, "blocks": len(members),
                     "comparable_pct": round(100 * float(t[0] / t[1]), 1),
                     **{f"{a}_ha": round(float(h) * PIXEL_HA) for a, h in zip(SEASON_AREAS, t[2:])}})
    return rows


def interval(counts, pick):
    """95 % interval of the IoU of the sum of counts (blocks x 4) over the resamples pick (resamples x blocks)."""
    return np.nanpercentile(scores(counts[pick].sum(1))["iou"], [2.5, 97.5])


def paired_diff(counts_a, counts_b, pick):
    """IoU(a) - IoU(b) over every labelled pixel, its 95 % interval, and the share of the resamples pick where a
    beats b -- the two models are scored on the same blocks, so this (not two separate intervals that happen to
    overlap) is the honest way to ask whether one beats the other: it looks at the difference itself, resample by
    resample, instead of at each model's own uncertainty in isolation."""
    diff = scores(counts_a.sum(0))["iou"] - scores(counts_b.sum(0))["iou"]
    d = scores(counts_a[pick].sum(1))["iou"] - scores(counts_b[pick].sum(1))["iou"]
    low, high = np.nanpercentile(d, [2.5, 97.5])
    return float(diff), float(low), float(high), float(np.nanmean(d > 0))


def write(name, rows):
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    blocks = load_blocks()
    for model in MODELS:
        if not mapped_with(model, SEASON, blocks):
            raise SystemExit(f"Some blocks have no {SEASON} map by {model}: run scripts/{model}_predict.py first")
    test = [r for r in blocks if r["split"] == "test"]
    print(f"U-Net vs Random Forest on {len(test)} test blocks", flush=True)
    conf = {r["block_id"]: tally(r["block_id"]) for r in test}

    groups = [("all", "", "test", test),
              *(("zone", region, zone, [r for r in test if r["zone"] == zone])
                for region, zone in dict.fromkeys((r["region"], r["zone"]) for r in test))]
    rng = np.random.default_rng(SEED)
    rows, block_rows, diff_rows = [], [], []
    for group, region, name, members in groups:
        pick = rng.integers(0, len(members), (BOOTSTRAP, len(members)))
        by_model = {}
        for model in MODELS:
            counts = by_model[model] = np.array([conf[r["block_id"]][model] for r in members])
            total = counts.sum(0)
            s = scores(total)
            low, high = interval(counts, pick)
            rows.append({"group": group, "region": region, "name": name, "blocks": len(members),
                         "pixels": int(total.sum()), "model": model, "iou": s["iou"], "iou_low": float(low),
                         "iou_high": float(high), **{k: v for k, v in s.items() if k != "iou"}})
        print(f"   {name} ({len(members)} blocks): IoU "
              + ", ".join(f"{r['model']} {r['iou']:.3f} ({r['iou_low']:.3f}-{r['iou_high']:.3f})"
                          for r in rows[-len(MODELS):]), flush=True)

        diff, low, high, win = paired_diff(by_model["unet"], by_model["rf"], pick)
        diff_rows.append({"group": group, "region": region, "name": name, "blocks": len(members),
                          "iou_diff": diff, "iou_diff_low": low, "iou_diff_high": high, "unet_win_share": win})
        print(f"      unet - rf: {diff:+.3f} ({low:+.3f} to {high:+.3f}); unet wins {win:.1%} of the resamples",
              flush=True)
    write("unet_vs_rf_test.csv", rows)
    write("unet_vs_rf_diff.csv", diff_rows)

    for r in test:
        for model in MODELS:
            block_rows.append({"block_id": r["block_id"], "zone": r["zone"], "model": model,
                               **dict(zip(("tn", "fp", "fn", "tp"), map(int, conf[r["block_id"]][model])))})
    write("unet_vs_rf_blocks.csv", block_rows)

    all_rows = [r for r in rows if r["group"] == "all"]
    best = max(all_rows, key=lambda r: r["iou"])
    print(f"\nBest on test: {best['model']} (IoU {best['iou']:.3f} vs "
          + ", ".join(f"{r['model']} {r['iou']:.3f}" for r in all_rows if r is not best) + ")")

    print(f"\nAreas over {len(blocks)} blocks", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        area = dict(zip((r["block_id"] for r in blocks), pool.map(area_tally, (r["block_id"] for r in blocks))))
    by_zone = area_rows(blocks, area)
    write("unet_area_by_zone.csv", by_zone)
    in_test = [r for r in by_zone if r["split"] == "test"]
    print(f"   mangrove in the test zones: U-Net {sum(r['unet_ha'] for r in in_test):,} ha, Random Forest "
          f"{sum(r['rf_ha'] for r in in_test):,} ha, label {sum(r['label_ha'] for r in in_test):,} ha, GMW "
          f"{sum(r['gmw_ha'] for r in in_test):,} ha")

    missing = [f"{model} {s}" for model in MODELS for s in SEASONS if not mapped_with(model, s, blocks)]
    if missing:
        print(f"   no unet_area_by_season.csv: missing maps of {', '.join(missing)} (run scripts/unet_predict.py "
              "and scripts/rf_predict.py with --season ...)")
        return
    with ProcessPoolExecutor(WORKERS) as pool:
        tallies = dict(zip((r["block_id"] for r in blocks), pool.map(season_tally, (r["block_id"] for r in blocks))))
    by_season = season_rows(blocks, tallies)
    write("unet_area_by_season.csv", by_season)
    for r in by_season:
        if r["zone"] == "Total" and r["region"]:
            print(f"   {r['region']} ({r['comparable_pct']} % comparable): U-Net "
                  + ", ".join(f"{s} {r[f'unet_{s}_ha']:,}" for s in SEASONS) + " ha; Random Forest "
                  + ", ".join(f"{s} {r[f'rf_{s}_ha']:,}" for s in SEASONS) + " ha; GMW "
                  + ", ".join(f"{g[4:]} {r[f'{g}_ha']:,}" for g in GMW_LAYERS) + " ha")


if __name__ == "__main__":
    main()
