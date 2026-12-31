"""Evolution, step 4: the maps of the three moments, the change map, the change by zone and the figures.

Decodes every block with the combination recommended by scripts/evolution_filters.py (reports/tables/
evolution_choice.csv: its version's thresholds and filter) and writes data/processed/change/unet/<block>.tif, on the
block's grid, uint8:
  bands 1-3  mangrove (1) or not (0) in 2017-18, 2019-20 and 2024-25 after the filter; 255 where the pixel is not
             comparable (mangrove.evolution) or does not count in this block
  band 4     change from 2017-18 to 2024-25: 0 stable without mangrove, 1 stable mangrove, 2 gain, 3 loss; 255 alike

Writes in reports/tables:
  evolution_by_zone.csv  by zone and split (with a total by region and in all): hectares of mangrove in each season
                         after the filter, gain, loss and net change in percent between each pair of seasons, and
                         GMW v4.1's hectares in 2018, 2020 and 2025 and its net change: the change table of the plan
  evolution_irma.csv     by region, a check of the reading of docs/evolution.md, step 3: the pixels the filtered maps
                         gain between 2017-18 and 2019-20, against the stable mangrove (mangrove in every season):
                         how many of them GMW 2018 already maps as mangrove, their median NDVI and clear dates in each
                         season's composite, and the share of them that look hazy or cloudy in it (blue reflectance
                         above HAZE: mangrove canopy reflects ~0.02 in blue; leftover cloud and haze raise it, while
                         a canopy that lost its leaves does not)

and in reports/figures:
  evolution_maps.png     for one block of each zone with the most change, the three moments, our change map and
                         GMW's from 2018 to 2025
  evolution_by_zone.png  net change 2017-18 to 2024-25 by zone: the maps as they are, after calibration and filter,
                         and GMW 2018 to 2025
  evolution_irma.png     the block of Jardines del Rey with the most gain 2017-18 to 2019-20, around it: the composite
                         in false colour (near infrared, red, green: healthy canopy is red), NDVI, the U-Net's
                         probability and GMW, in each season

Run from the repository root after scripts/evolution_filters.py:
    python scripts/evolution_maps.py
"""
import csv
import os
import textwrap
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from evolution_filters import FILTERS, MODEL, SEASON_PAIRS, read_thresholds  # noqa: E402
from mangrove import paths  # noqa: E402
from mangrove.change import counts, evidence  # noqa: E402
from mangrove.dataset import BANDS, SEASONS, counted, load_blocks, read  # noqa: E402
from mangrove.evolution import (GMW_LAYERS, GMW_OF, HAZE, check_maps, grouped, ha, hazy, load, pct,  # noqa: E402
                                sum_of, write_table)

OUT = paths.CHANGE / MODEL
NONE = 255
FIRST, LAST = SEASONS[0], SEASONS[-1]
WORKERS = min(8, os.cpu_count() or 1)

# Colours (reference palette of the dataviz guide): identity of each class, never green against red.
SURFACE, NO_DATA, INK, INK_2 = "#efefef", "#ffffff", "#191919", "#666666"
MANGROVE, GAIN, LOSS = "#00b894", "#257de0", "#f47230"
STATE_CMAP = ListedColormap([SURFACE, MANGROVE])
CHANGE_CMAP = ListedColormap([SURFACE, MANGROVE, GAIN, LOSS])
CROP = 256  # pixels on a side of the window of evolution_irma.png


def recommended():
    with open(paths.TABLES / "evolution_choice.csv", encoding="utf-8") as f:
        r = next(r for r in csv.DictReader(f) if r["recommended"] == "1")
    return r["version"], r["filter"], float(r["param"])


def decode(block_id, region, thresholds, choice):
    """(comparable, state, gmw): the filtered state of each season over the whole block (seasons x rows x cols, bool,
    False where not comparable), with the loaded comparable pixels and GMW."""
    version, name, param = choice
    comparable, prob, gmw = load(block_id)
    decode_states, _, haze = FILTERS[name]
    unseen = np.stack([hazy(block_id, s)[comparable] for s in SEASONS]) if haze else None
    L = evidence([prob[MODEL, s][comparable] for s in SEASONS], [thresholds[version, region][s] for s in SEASONS],
                 unseen)
    state = np.zeros((len(SEASONS), *comparable.shape), bool)
    state[:, comparable] = decode_states(L, param)
    return comparable, state, gmw


def ndvi(block_id, season, x=None):
    x = read(block_id, season)[0] if x is None else x
    nir, red = x[BANDS.index("nir")], x[BANDS.index("red")]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (nir - red) / (nir + red)


def clear_dates(block_id, season):
    with rasterio.open(paths.composite_path(season, block_id)) as src:
        return src.read(src.descriptions.index("clear_dates") + 1)


def block_change(block_id, region, thresholds, choice):
    """Writes the change file of a block; returns its counts per pair, its mangrove per season, GMW's per year,
    the per-season pixel counts of its gain 2017-18 to 2019-20 and stable mangrove (with NDVI and clear dates for
    evolution_irma.csv), and its change 2017-18 to 2024-25 in pixels (gain, loss)."""
    comparable, state, gmw = decode(block_id, region, thresholds, choice)
    with rasterio.open(paths.prediction_path(MODEL, SEASONS[1], block_id)) as src:
        profile = src.profile
    profile.update(count=4, dtype="uint8", nodata=NONE, compress="deflate")
    out = np.full((4, *comparable.shape), NONE, "uint8")
    out[:3, comparable] = state[:, comparable]
    a, b = state[0], state[-1]
    out[3, comparable] = np.select([a & b, ~a & b, a & ~b], [1, 2, 3], 0)[comparable]
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(OUT / f"{block_id}.tif", "w", **profile) as dst:
        dst.write(out)
        dst.update_tags(model=MODEL, version=choice[0], filter=choice[1], param=str(choice[2]),
                        seasons=",".join(SEASONS))
        for i, s in enumerate(SEASONS, 1):
            dst.set_band_description(i, f"mangrove in {s} after the filter: 1 yes, 0 no, 255 not comparable")
        dst.set_band_description(4, f"{FIRST} to {LAST}: 0 stable without mangrove, 1 stable mangrove, 2 gain, "
                                    f"3 loss, 255 not comparable")

    res = {"mangrove": np.array([(state[i] & comparable).sum() for i in range(len(SEASONS))]),
           "gmw": np.array([(gmw[layer] & comparable).sum() for layer in GMW_LAYERS]),
           "change": np.array([(~a & b & comparable).sum(), (a & ~b).sum()])}
    for x, y in SEASON_PAIRS:
        i, j = SEASONS.index(x), SEASONS.index(y)
        res[x, y] = counts(state[i], state[j], gmw[GMW_OF[x]], gmw[GMW_OF[y]], comparable)
        if (x, y) == (FIRST, LAST) and not (res[x, y][1:3] == res["change"]).all():
            raise AssertionError(f"{block_id}: the change band disagrees with the counts")
    gain = comparable & ~state[0] & state[1]
    stable = comparable & state.all(0)
    res["irma"] = {"gain": gain.sum(), "gain_gmw_2018": (gain & gmw["gmw_2018"]).sum(), "stable": stable.sum(),
                   "ndvi": {}, "clear": {}, "hazy": {}}
    for s in SEASONS:
        x = read(block_id, s)[0]
        v, c, h = ndvi(block_id, s, x), clear_dates(block_id, s), x[BANDS.index("blue")] > HAZE
        res["irma"]["ndvi"][s] = (v[gain], v[stable])
        res["irma"]["clear"][s] = (c[gain], c[stable])
        res["irma"]["hazy"][s] = (h[gain], h[stable])
    return res


def zone_rows(blocks, res):
    rows = []
    for region, zone, split, members in grouped(blocks):
        ids = [r["block_id"] for r in members]
        m, g = sum_of(res, ids, "mangrove"), sum_of(res, ids, "gmw")
        row = {"region": region, "zone": zone, "split": split, "blocks": len(ids),
               **{f"mangrove_{s}_ha": ha(v) for s, v in zip(SEASONS, m)}}
        for x, y in SEASON_PAIRS:
            stable, gain, loss = sum_of(res, ids, (x, y))[:3]
            key = f"{x}_{y}"
            row.update({f"{key}_gain_ha": ha(gain), f"{key}_loss_ha": ha(loss),
                        f"{key}_net_pct": pct(gain - loss, stable + loss)})
        row.update({f"{layer}_ha": ha(v) for layer, v in zip(GMW_LAYERS, g)})
        row["gmw_2018_2025_net_pct"] = pct(g[-1] - g[0], g[0])
        rows.append(row)
    return rows


def irma_rows(blocks, res):
    rows = []
    for region in dict.fromkeys(r["region"] for r in blocks):
        ids = [r["block_id"] for r in blocks if r["region"] == region]
        gain = sum(res[b]["irma"]["gain"] for b in ids)
        row = {"region": region, f"gain_{FIRST}_{SEASONS[1]}_ha": ha(gain),
               "gain_in_gmw_2018_pct": pct(sum(res[b]["irma"]["gain_gmw_2018"] for b in ids), gain),
               "stable_mangrove_ha": ha(sum(res[b]["irma"]["stable"] for b in ids))}
        for what, key in (("ndvi", "ndvi"), ("clear_dates", "clear"), ("hazy_pct", "hazy")):
            for s in SEASONS:
                for k, label in ((0, "gain"), (1, "stable")):
                    v = np.concatenate([res[b]["irma"][key][s][k] for b in ids]).astype("float32")
                    stat = 100 * np.mean(v) if key == "hazy" else np.nanmedian(v)
                    row[f"{label}_{what}_{s}"] = round(float(stat), 3) if v.size else float("nan")
        rows.append(row)
    return rows


def style(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#d0d0d0")


def show(ax, band, cmap, comparable):
    img = np.where(comparable, band, np.nan)
    ax.set_facecolor(NO_DATA)
    ax.imshow(img, cmap=cmap, vmin=0, vmax=cmap.N - 1, interpolation="nearest")
    style(ax)


def maps_figure(blocks, res):
    picks = []
    for zone in dict.fromkeys(r["zone"] for r in blocks if r["split"] in ("test", "train", "val")):
        members = [r for r in blocks if r["zone"] == zone and r["split"] != "buffer"]
        picks.append(max(members, key=lambda r: res[r["block_id"]]["change"].sum()))
    cols = [*SEASONS, f"Cambio {FIRST} → {LAST}", "GMW 2018 → 2025"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.4 * len(cols), 2.5 * len(picks)))
    for i, r in enumerate(picks):
        b = r["block_id"]
        with rasterio.open(OUT / f"{b}.tif") as src:
            band = src.read()
        comparable = band[0] != NONE
        g18 = rasterio.open(paths.label_path("gmw_2018", b)).read(1) == 1
        g25 = rasterio.open(paths.label_path("gmw_2025", b)).read(1) == 1
        gmw_change = np.select([g18 & g25, ~g18 & g25, g18 & ~g25], [1, 2, 3], 0)
        for j, s in enumerate(SEASONS):
            show(axes[i, j], band[j], STATE_CMAP, comparable)
        show(axes[i, 3], band[3], CHANGE_CMAP, comparable)
        show(axes[i, 4], gmw_change, CHANGE_CMAP, comparable & counted(b))
        axes[i, 0].set_ylabel(f"{r['zone'].split(': ')[-1][:28]}\n{b} ({r['split']})", fontsize=8, color=INK)
    for j, c in enumerate(cols):
        axes[0, j].set_title(c, fontsize=9, color=INK)
    fig.legend(handles=[Patch(color=SURFACE, label="sin manglar"), Patch(color=MANGROVE, label="manglar (estable)"),
                        Patch(color=GAIN, label="ganancia"), Patch(color=LOSS, label="pérdida"),
                        Patch(facecolor=NO_DATA, edgecolor="#d0d0d0", label="no comparable")],
               loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Manglar de la U-Net en tres momentos, tras calibrar y filtrar (HMM), y su cambio frente a GMW v4.1",
                 fontsize=11, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(paths.FIGURES / "evolution_maps.png", dpi=150)
    plt.close(fig)


def by_zone_figure(rows):
    raw = {}
    with open(paths.TABLES / "evolution_filters.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["version"], r["filter"], float(r["param"]), r["from"], r["to"]) == ("fixed", "hmm", 0.5, FIRST, LAST):
                raw[r["region"], r["zone"], r["split"]] = float(r["net_pct"])
    zones = [r for r in rows if r["split"] in ("train", "val", "test") or r["zone"] == "Total"]
    labels = [textwrap.fill((r["zone"].split(": ")[-1] if r["zone"] != "Total" else f"Total {r['region'] or 'general'}")
                            + (f" ({r['split']})" if r["split"] else ""), 34) for r in zones]
    series = [("Mapas tal cual (umbral fijo, sin filtro)", [raw[r["region"], r["zone"], r["split"]] for r in zones],
               LOSS),
              ("Calibrados y filtrados (HMM)", [r[f"{FIRST}_{LAST}_net_pct"] for r in zones], GAIN),
              ("GMW v4.1, 2018 → 2025", [r["gmw_2018_2025_net_pct"] for r in zones], INK_2)]
    y = np.arange(len(zones))
    h = 0.26
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(zones) + 1.6))
    for k, (name, values, color) in enumerate(series):
        ax.barh(y + (k - 1) * h, values, height=h * 0.9, color=color, label=name)
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_yticks(y, labels, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel(f"Cambio neto del área de manglar, {FIRST} → {LAST} (%)", fontsize=9, color=INK)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", labelsize=8, colors=INK_2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Cambio neto por zona: los mapas tal cual inventan expansión;\ncalibrados y filtrados se acercan a GMW",
                 fontsize=10, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(paths.FIGURES / "evolution_by_zone.png", dpi=150)
    plt.close(fig)


def irma_figure(blocks, thresholds, choice):
    candidates = [r for r in blocks if r["zone"].endswith("Jardines del Rey") and r["split"] == "test"]
    best = None
    for r in candidates:
        comparable, state, _ = decode(r["block_id"], r["region"], thresholds, choice)
        gain = (comparable & ~state[0] & state[1]).astype("float32")
        k = np.ones(CROP // 4)
        density = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, gain)
        density = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, density)
        i, j = np.unravel_index(np.argmax(density), density.shape)
        if best is None or density[i, j] > best[0]:
            best = (density[i, j], r, i, j)
    _, r, i, j = best
    b = r["block_id"]
    r0 = int(np.clip(i - CROP // 2, 0, density.shape[0] - CROP))
    c0 = int(np.clip(j - CROP // 2, 0, density.shape[1] - CROP))
    win = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))
    rows = ["Falso color (IR cercano, rojo, verde)", "NDVI", "Probabilidad U-Net", "GMW v4.1"]
    fig, axes = plt.subplots(len(rows), len(SEASONS), figsize=(3 * len(SEASONS), 3 * len(rows)))
    for k, s in enumerate(SEASONS):
        x = read(b, s)[0][:, win[0], win[1]]
        rgb = np.stack([x[BANDS.index(n)] for n in ("nir", "red", "green")], -1)
        lo, hi = np.nanpercentile(rgb, 2, axis=(0, 1)), np.nanpercentile(rgb, 98, axis=(0, 1))
        axes[0, k].imshow(np.clip((rgb - lo) / (hi - lo), 0, 1))
        axes[1, k].imshow(ndvi(b, s)[win], cmap="Greens", vmin=0, vmax=0.9)
        with rasterio.open(paths.prediction_path(MODEL, s, b)) as src:
            p = src.read(1)[win].astype("float32")
        axes[2, k].imshow(np.where(p == NONE, np.nan, p), cmap="Blues", vmin=0, vmax=100)
        with rasterio.open(paths.label_path(GMW_OF[s], b)) as src:
            axes[3, k].imshow(src.read(1)[win] == 1, cmap=STATE_CMAP, vmin=0, vmax=1, interpolation="nearest")
        axes[0, k].set_title(f"{s}\n(GMW: {GMW_OF[s][4:]})", fontsize=9, color=INK)
        for a in axes[:, k]:
            style(a)
    for a, label in zip(axes[:, 0], rows):
        a.set_ylabel(label, fontsize=9, color=INK)
    fig.suptitle(f"Jardines del Rey, {b} (test), {CROP * 10 / 1000:.1f} km de lado: la zona con más ganancia "
                 f"{FIRST} → {SEASONS[1]}", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(paths.FIGURES / "evolution_irma.png", dpi=150)
    plt.close(fig)
    return b, (r0, c0)


def main():
    blocks = load_blocks()
    check_maps(blocks)
    regions = list(dict.fromkeys(r["region"] for r in blocks))
    thresholds = read_thresholds(regions)
    choice = recommended()
    print(f"Change maps of {len(blocks)} blocks with {choice[0]} thresholds and {choice[1]} {choice[2]}", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        res = dict(zip((r["block_id"] for r in blocks),
                       pool.map(partial(block_change, thresholds=thresholds, choice=choice),
                                (r["block_id"] for r in blocks), (r["region"] for r in blocks))))
    zones = zone_rows(blocks, res)
    write_table("evolution_by_zone.csv", zones)
    irma = irma_rows(blocks, res)
    write_table("evolution_irma.csv", irma)
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    maps_figure(blocks, res)
    by_zone_figure(zones)
    b, corner = irma_figure(blocks, thresholds, choice)

    for r in zones:
        if r["zone"] == "Total":
            print(f"   {r['region'] or 'All':<42} " + ", ".join(f"{s} {r[f'mangrove_{s}_ha']:,}" for s in SEASONS)
                  + f" ha; net {r[f'{FIRST}_{LAST}_net_pct']:+.1f} % (GMW {r['gmw_2018_2025_net_pct']:+.1f} %)")
    for r in irma:
        print(f"   {r['region']}: gain {FIRST} to {SEASONS[1]} {r[f'gain_{FIRST}_{SEASONS[1]}_ha']:,} ha, "
              f"{r['gain_in_gmw_2018_pct']} % already mangrove in GMW 2018; NDVI of the gain "
              + ", ".join(f"{s} {r[f'gain_ndvi_{s}']}" for s in SEASONS) + "; of the stable mangrove "
              + ", ".join(f"{s} {r[f'stable_ndvi_{s}']}" for s in SEASONS) + "; clear dates of the gain "
              + ", ".join(f"{s} {r[f'gain_clear_dates_{s}']}" for s in SEASONS) + "; hazy share of the gain "
              + ", ".join(f"{s} {r[f'gain_hazy_pct_{s}']} %" for s in SEASONS))
    print(f"   figures in reports/figures (evolution_irma.png: {b}, window at row {corner[0]}, col {corner[1]})")


if __name__ == "__main__":
    main()
