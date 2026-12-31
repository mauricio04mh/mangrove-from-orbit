"""Evolution, step 4: the maps of the three moments, the change map, the change by zone and the figures.

Decodes every block with the combination recommended by scripts/evolution_filters.py (reports/tables/
evolution_choice.csv: its version's thresholds and filter) and writes data/processed/change/unet/<block>.tif, on the
block's grid, uint8:
  bands 1-3  mangrove (1) or not (0) in 2017-18, 2019-20 and 2024-25 after the filter; 255 where the pixel is not
             comparable (mangrove.evolution) or does not count in this block
  band 4     change from 2017-18 to 2024-25: 0 stable without mangrove, 1 stable mangrove, 2 gain, 3 loss; 255 alike

and the same four bands for each region in one file, data/processed/change/unet_mosaic/<region>.tif (every block of
the region is in UTM 17N; where blocks overlap, the one each pixel counts in gives it): the maps of the three moments
and the change map of the plan, whole, to open in a GIS.

Writes in reports/tables:
  evolution_by_zone.csv  by zone and split (with a total by region and in all): hectares of mangrove in each season
                         after the filter, gain, loss and net change in percent between each pair of seasons, and
                         GMW v4.1's hectares in 2018, 2020 and 2025 and its net change between the matching years:
                         the change table of the plan. Each net change has its 95 % interval (_low, _high) and so has
                         its difference from GMW's (diff_low, diff_high), from resampling the blocks of the group
                         BOOTSTRAP times: neighbouring pixels are alike, so the block is the unit that varies.
                         few_blocks marks groups of fewer than FEW_BLOCKS blocks, whose interval is indicative only
  evolution_timing.csv   by region, a check of when the change happens (docs/evolution.md, step 4): the pixels the filtered maps
                         gain between 2017-18 and 2019-20, against the stable mangrove (mangrove in every season):
                         how many of them GMW 2018 already maps as mangrove, their median NDVI and clear dates in each
                         season's composite, and the share of them that look hazy or cloudy in it (blue reflectance
                         above HAZE: mangrove canopy reflects ~0.02 in blue; leftover cloud and haze raise it, while
                         a canopy that lost its leaves does not)

and in reports/figures:
  evolution_maps.png     for one block of each zone with the most change, the three moments, our change map and
                         GMW's from 2018 to 2025
  evolution_by_zone.png  net change by zone, 2017-18 to 2024-25 and 2019-20 to 2024-25 (the period to read in the
                         north, whose 2017-18 composite is hazy): the maps as they are, after calibration and filter,
                         and GMW over the matching years; each zone labelled with its number of blocks
  evolution_regions.png  the change map of each region, whole
  evolution_timing.png   the block of Jardines del Rey with the most gain 2017-18 to 2019-20, around it: the composite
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
from rasterio.enums import Resampling  # noqa: E402
from rasterio.merge import merge  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

from evolution_filters import FILTERS, SEASON_PAIRS, read_thresholds  # noqa: E402
from mangrove import paths  # noqa: E402
from mangrove.change import counts, evidence  # noqa: E402
from mangrove.dataset import BANDS, SEASONS, counted, load_blocks, read  # noqa: E402
from mangrove.evolution import (GMW_LAYERS, GMW_OF, HAZE, MODEL, check_maps, grouped, ha, hazy, load,  # noqa: E402
                                pct, read_band, sum_of, write_table)

OUT = paths.CHANGE / MODEL
MOSAIC = paths.CHANGE / f"{MODEL}_mosaic"
NONE = 255
BOOTSTRAP = 2000
SEED = 2020
OVERVIEW = 1600  # pixels on the long side of each region in evolution_regions.png
FIRST, LAST = SEASONS[0], SEASONS[-1]
FEW_BLOCKS = 4  # below this the block bootstrap has too few units for a reliable interval
WORKERS = min(8, os.cpu_count() or 1)

# Colours (reference palette of the dataviz guide): identity of each class, never green against red.
SURFACE, NO_DATA, INK, INK_2 = "#efefef", "#ffffff", "#191919", "#666666"
MANGROVE, GAIN, LOSS = "#00b894", "#257de0", "#f47230"
STATE_CMAP = ListedColormap([SURFACE, MANGROVE])
CHANGE_CMAP = ListedColormap([SURFACE, MANGROVE, GAIN, LOSS])
CROP = 256  # pixels on a side of the window of evolution_timing.png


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
    the per-season pixel counts of its gain 2017-18 to 2019-20 and stable mangrove (with NDVI, clear dates and haze
    for evolution_timing.csv), and its change 2017-18 to 2024-25 in pixels (gain, loss)."""
    comparable, state, gmw = decode(block_id, region, thresholds, choice)
    with rasterio.open(paths.prediction_path(MODEL, SEASONS[1], block_id)) as src:
        profile = src.profile
    profile.update(count=4, dtype="uint8", nodata=NONE, compress="deflate", photometric="minisblack")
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
    res["timing"] = {"gain": gain.sum(), "gain_gmw_2018": (gain & gmw["gmw_2018"]).sum(), "stable": stable.sum(),
                   "ndvi": {}, "clear": {}, "hazy": {}}
    for s in SEASONS:
        x = read(block_id, s)[0]
        v, c, h = ndvi(block_id, s, x), clear_dates(block_id, s), x[BANDS.index("blue")] > HAZE
        res["timing"]["ndvi"][s] = (v[gain], v[stable])
        res["timing"]["clear"][s] = (c[gain], c[stable])
        res["timing"]["hazy"][s] = (h[gain], h[stable])
    return res


def nets(c):
    """Our net change and GMW's, in percent, from counts (..., 9) of mangrove.change.counts."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (100 * (c[..., 1] - c[..., 2]) / (c[..., 0] + c[..., 2]),
                100 * (c[..., 6] - c[..., 7]) / (c[..., 5] + c[..., 7]))


def zone_rows(blocks, res, rng):
    rows = []
    for region, zone, split, members in grouped(blocks):
        ids = [r["block_id"] for r in members]
        pick = rng.integers(0, len(ids), (BOOTSTRAP, len(ids)))
        m, g = sum_of(res, ids, "mangrove"), sum_of(res, ids, "gmw")
        row = {"region": region, "zone": zone, "split": split, "blocks": len(ids), "few_blocks": len(ids) < FEW_BLOCKS,
               **{f"mangrove_{s}_ha": ha(v) for s, v in zip(SEASONS, m)},
               **{f"{layer}_ha": ha(v) for layer, v in zip(GMW_LAYERS, g)}}
        for x, y in SEASON_PAIRS:
            per_block = np.array([res[b][x, y] for b in ids], float)
            stable, gain, loss = per_block.sum(0)[:3]
            ours, theirs = nets(per_block[pick].sum(1))
            key = f"{x}_{y}"
            row.update({f"{key}_gain_ha": ha(gain), f"{key}_loss_ha": ha(loss),
                        f"{key}_net_pct": pct(gain - loss, stable + loss),
                        f"{key}_net_low": round(float(np.nanpercentile(ours, 2.5)), 1),
                        f"{key}_net_high": round(float(np.nanpercentile(ours, 97.5)), 1),
                        f"{key}_gmw_net_pct": round(float(nets(per_block.sum(0))[1]), 1),
                        f"{key}_diff_low": round(float(np.nanpercentile(ours - theirs, 2.5)), 1),
                        f"{key}_diff_high": round(float(np.nanpercentile(ours - theirs, 97.5)), 1)})
        rows.append(row)
    return rows


def timing_rows(blocks, res):
    rows = []
    for region in dict.fromkeys(r["region"] for r in blocks):
        ids = [r["block_id"] for r in blocks if r["region"] == region]
        gain = sum(res[b]["timing"]["gain"] for b in ids)
        row = {"region": region, f"gain_{FIRST}_{SEASONS[1]}_ha": ha(gain),
               "gain_in_gmw_2018_pct": pct(sum(res[b]["timing"]["gain_gmw_2018"] for b in ids), gain),
               "stable_mangrove_ha": ha(sum(res[b]["timing"]["stable"] for b in ids))}
        for what, key in (("ndvi", "ndvi"), ("clear_dates", "clear"), ("hazy_pct", "hazy")):
            for s in SEASONS:
                for k, label in ((0, "gain"), (1, "stable")):
                    v = np.concatenate([res[b]["timing"][key][s][k] for b in ids]).astype("float32")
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
        g18 = read_band(paths.label_path("gmw_2018", b), 1) == 1
        g25 = read_band(paths.label_path("gmw_2025", b), 1) == 1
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
    pairs = [(FIRST, LAST), (SEASONS[1], LAST)]
    raw = {}
    with open(paths.TABLES / "evolution_filters.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["version"], r["filter"], float(r["param"])) == ("fixed", "hmm", 0.5) and (r["from"], r["to"]) in pairs:
                raw[r["from"], r["to"], r["region"], r["zone"], r["split"]] = float(r["net_pct"])
    zones = [r for r in rows if r["split"] in ("train", "val", "test") or r["zone"] == "Total"]
    labels = [textwrap.fill((r["zone"].split(": ")[-1] if r["zone"] != "Total" else f"Total {r['region'] or 'general'}")
                            + (f" ({r['split']})" if r["split"] else ""), 34)
              + f"\n{r['blocks']} bloque{'s' if r['blocks'] > 1 else ''}" + (" (pocos)" if r["few_blocks"] else "")
              for r in zones]
    y = np.arange(len(zones))
    h = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.7 * len(zones) + 1.8), sharey=True)
    for ax, (x0, x1) in zip(axes, pairs):
        key = f"{x0}_{x1}"
        series = [("Mapas tal cual (umbral fijo, sin filtro)",
                   [raw[x0, x1, r["region"], r["zone"], r["split"]] for r in zones], LOSS),
                  ("Calibrados y filtrados (HMM), con su intervalo del 95 %", [r[f"{key}_net_pct"] for r in zones], GAIN),
                  ("GMW v4.1 en los años equivalentes", [r[f"{key}_gmw_net_pct"] for r in zones], INK_2)]
        for k, (name, values, color) in enumerate(series):
            ax.barh(y + (k - 1) * h, values, height=h * 0.9, color=color, label=name)
        net = np.array([r[f"{key}_net_pct"] for r in zones])
        low, high = np.array([r[f"{key}_net_low"] for r in zones]), np.array([r[f"{key}_net_high"] for r in zones])
        ax.errorbar(net, y, xerr=[net - low, high - net], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.set_title(f"{x0} → {x1} (GMW {GMW_OF[x0][4:]} → {GMW_OF[x1][4:]})", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Cambio neto del área de manglar (%)", fontsize=9, color=INK)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=8, colors=INK_2)
    axes[0].set_yticks(y, labels, fontsize=8, color=INK)
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Cambio neto por zona: los mapas tal cual inventan expansión; calibrados y filtrados la reducen a pocos "
                 f"puntos.\nEn el Norte el periodo fiable es {SEASONS[1]} → {LAST} (bruma en {FIRST}); ahí GMW ve una "
                 "ganancia en los cayos que el modelo no ve.", fontsize=10, color=INK, x=0.02, y=0.985, ha="left")
    fig.subplots_adjust(left=0.17, right=0.98, top=0.86, bottom=0.07, wspace=0.06)
    fig.savefig(paths.FIGURES / "evolution_by_zone.png", dpi=150)
    plt.close(fig)


def timing_figure(blocks, thresholds, choice):
    candidates = [r for r in blocks if r["zone"].endswith("Jardines del Rey") and r["split"] == "test"]
    best = None
    for r in candidates:
        comparable, state, _ = decode(r["block_id"], r["region"], thresholds, choice)
        gain = (comparable & ~state[0] & state[1]).astype("float32")
        density = uniform_filter(gain, CROP // 4, mode="constant")
        i, j = np.unravel_index(np.argmax(density), density.shape)
        if best is None or density[i, j] > best[0]:
            best = (density[i, j], r, i, j, density.shape)
    _, r, i, j, shape = best
    b = r["block_id"]
    r0 = int(np.clip(i - CROP // 2, 0, shape[0] - CROP))
    c0 = int(np.clip(j - CROP // 2, 0, shape[1] - CROP))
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
    fig.savefig(paths.FIGURES / "evolution_timing.png", dpi=150)
    plt.close(fig)
    return b, (r0, c0)


def slug(region):
    return "zapata" if region.startswith("Ciénaga") else "norte" if region.startswith("Norte") else region.lower()


def write_mosaics(blocks):
    """One file per region with the four bands of every block; {region: path}."""
    MOSAIC.mkdir(parents=True, exist_ok=True)
    out = {}
    for region in dict.fromkeys(r["region"] for r in blocks):
        files = [OUT / f"{r['block_id']}.tif" for r in blocks if r["region"] == region]
        data, transform = merge(files, nodata=NONE, method="first")  # a pixel counts in one block, 255 in the rest
        with rasterio.open(files[0]) as src:
            profile, descriptions, tags = src.profile, src.descriptions, src.tags()
        profile.update(width=data.shape[2], height=data.shape[1], transform=transform, tiled=True, blockxsize=512,
                       blockysize=512, compress="deflate")
        path = MOSAIC / f"{slug(region)}.tif"
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(data)
            dst.update_tags(**tags, region=region)
            for i, d in enumerate(descriptions, 1):
                dst.set_band_description(i, d)
        out[region] = path
    return out


VERSION_NAMES = {"fixed": "umbral fijo", "calibrated": "un umbral por temporada", "regional": "umbrales por región"}
FILTER_NAMES = {"margin": "margen", "hmm": "HMM", "hmm_haze": "HMM sin bruma"}


def regions_figure(mosaics, choice):
    fig, axes = plt.subplots(1, len(mosaics), figsize=(7 * len(mosaics), 6))
    for ax, (region, path) in zip(np.atleast_1d(axes), mosaics.items()):
        with rasterio.open(path) as src:
            f = max(src.width, src.height) / OVERVIEW
            band = src.read(4, out_shape=(round(src.height / f), round(src.width / f)), resampling=Resampling.mode)
            km = src.width * src.res[0] / 1000
        show(ax, band, CHANGE_CMAP, band != NONE)
        ax.set_title(f"{region}\n{km:.0f} km de ancho; cada punto resume {f * src.res[0]:.0f} m (clase más frecuente)",
                     fontsize=10, color=INK)
    fig.legend(handles=[Patch(color=SURFACE, label="sin manglar"), Patch(color=MANGROVE, label="manglar estable"),
                        Patch(color=GAIN, label="ganancia"), Patch(color=LOSS, label="pérdida"),
                        Patch(facecolor=NO_DATA, edgecolor="#d0d0d0", label="fuera de los bloques o no comparable")],
               loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"Cambio del manglar {FIRST} → {LAST} por región (U-Net calibrada, {VERSION_NAMES[choice[0]]}, "
                 f"{FILTER_NAMES[choice[1]]} {choice[2]:g})",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(paths.FIGURES / "evolution_regions.png", dpi=150)
    plt.close(fig)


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
    zones = zone_rows(blocks, res, np.random.default_rng(SEED))
    write_table("evolution_by_zone.csv", zones)
    timing = timing_rows(blocks, res)
    write_table("evolution_timing.csv", timing)
    mosaics = write_mosaics(blocks)
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    maps_figure(blocks, res)
    by_zone_figure(zones)
    regions_figure(mosaics, choice)
    b, corner = timing_figure(blocks, thresholds, choice)

    for r in zones:
        if r["zone"] == "Total":
            k = f"{FIRST}_{LAST}"
            print(f"   {r['region'] or 'All':<42} " + ", ".join(f"{s} {r[f'mangrove_{s}_ha']:,}" for s in SEASONS)
                  + f" ha; net {r[f'{k}_net_pct']:+.1f} % ({r[f'{k}_net_low']:+.1f} to {r[f'{k}_net_high']:+.1f}), "
                    f"GMW {r[f'{k}_gmw_net_pct']:+.1f} %, difference {r[f'{k}_diff_low']:+.1f} to "
                    f"{r[f'{k}_diff_high']:+.1f}")
    for r in timing:
        print(f"   {r['region']}: gain {FIRST} to {SEASONS[1]} {r[f'gain_{FIRST}_{SEASONS[1]}_ha']:,} ha, "
              f"{r['gain_in_gmw_2018_pct']} % already mangrove in GMW 2018; NDVI of the gain "
              + ", ".join(f"{s} {r[f'gain_ndvi_{s}']}" for s in SEASONS) + "; of the stable mangrove "
              + ", ".join(f"{s} {r[f'stable_ndvi_{s}']}" for s in SEASONS) + "; clear dates of the gain "
              + ", ".join(f"{s} {r[f'gain_clear_dates_{s}']}" for s in SEASONS) + "; hazy share of the gain "
              + ", ".join(f"{s} {r[f'gain_hazy_pct_{s}']} %" for s in SEASONS))
    print(f"   mosaics in {MOSAIC}; figures in reports/figures (evolution_timing.png: {b}, window at row "
          f"{corner[0]}, col {corner[1]})")


if __name__ == "__main__":
    main()
