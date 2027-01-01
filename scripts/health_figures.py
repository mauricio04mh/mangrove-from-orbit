"""Health, step 6: the figures of the stage, in reports/figures.

  health_map_<region>.png  the groups of canopy state (mangrove.health.GROUPS) of a region in the three seasons; each point
                           is the most frequent group of a square of about 60 to 70 m
  health_by_zone.png       share of dense mangrove by zone and season, with its 95 % interval (health_by_zone.csv)

Run from the repository root after scripts/health_maps.py:
    python scripts/health_figures.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from rasterio.io import MemoryFile  # noqa: E402
from rasterio.merge import merge  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402

from mangrove import paths  # noqa: E402
from mangrove.dataset import SEASONS, load_blocks  # noqa: E402
from mangrove.health import GROUPS, health_path  # noqa: E402

LONG_SIDE = 1600  # pixels of the long side of a region
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#efefef"
# Colours of the dataviz reference palette, checked for colour blindness; dense keeps the colour of mangrove in stage 5
STYLE = {"dense": ("#00b894", "tupido"), "sparse": ("#f47230", "ralo o dañado"),
         "water_or_dead": ("#257de0", "agua o manglar muerto inundado")}
OUTSIDE, NOT_MANGROVE = 0, 1


def overview(region, season, blocks):
    """(codes, metres a point): 0 outside the blocks, 1 without mangrove or not assessed, 2, 3, 4 the groups in order."""
    group = np.zeros(max(c for cs in GROUPS.values() for c in cs) + 1, "uint8")
    for i, cs in enumerate(GROUPS.values(), 2):
        group[list(cs)] = i
    files = []
    for r in blocks:
        if r["region"] != region:
            continue
        with rasterio.open(health_path(season, r["block_id"])) as src:
            cls, profile = src.read(1), src.profile
        profile.update(count=1, dtype="uint8", nodata=0)
        files.append(MemoryFile())
        with files[-1].open(**profile) as dst:
            dst.write(np.where(cls > 0, group[np.maximum(cls, 0)], NOT_MANGROVE).astype("uint8"), 1)
    # where two blocks overlap, the one with mangrove wins: a pixel is counted in one of them only
    opened = [f.open() for f in files]
    data, transform = merge(opened, method="max")
    step = max(data.shape[1:]) / LONG_SIDE
    profile.update(width=data.shape[2], height=data.shape[1], transform=transform)
    with MemoryFile() as f:
        with f.open(**{**profile, "nodata": None}) as dst:
            dst.write(data)
        with f.open() as src:
            small = src.read(1, out_shape=tuple(round(n / step) for n in data.shape[1:]), resampling=Resampling.mode)
    for o in opened + files:
        o.close()
    return small, step * transform.a


def map_figure(region, slug, blocks):
    maps = {s: overview(region, s, blocks) for s in SEASONS}
    height, width = maps[SEASONS[0]][0].shape
    fig, axes = plt.subplots(2, 2, figsize=(14, 14 * height / width + 1.1))
    cmap = ListedColormap(["#ffffff", SURFACE, *(STYLE[g][0] for g in GROUPS)])
    for ax, (s, (codes, metres)) in zip(axes.flat, maps.items()):
        ax.imshow(codes, cmap=cmap, vmin=0, vmax=len(cmap.colors) - 1, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color("#d0d0d0")
        ax.set_title(s, fontsize=12, color=INK, loc="left")
        bar = 10_000 / metres  # 10 km
        ax.plot([width * .97 - bar, width * .97], [height * .05] * 2, color=INK, lw=2, solid_capstyle="butt")
        ax.text(width * .97 - bar / 2, height * .065, "10 km", ha="center", va="top", fontsize=9, color=INK)
    fig.suptitle(f"Estado del manglar: {region}", fontsize=14, color=INK, x=.02, ha="left", y=.995)
    axes[1, 1].axis("off")
    axes[1, 1].legend(handles=[*(Patch(color=c, label=t) for c, t in (STYLE[g] for g in GROUPS)),
                               Patch(color=SURFACE, label="sin manglar o con bruma"),
                               Patch(facecolor="#ffffff", edgecolor="#d0d0d0", label="fuera de los bloques")],
                      loc="upper left", frameon=False, fontsize=12, labelcolor=INK, labelspacing=.8)
    axes[1, 1].text(.03, .32, f"Cada punto resume unos {metres:.0f} m: se pinta lo más frecuente.\n"
                    "El agua o manglar muerto inundado es un 2 %\ny casi no se ve a esta escala.",
                    transform=axes[1, 1].transAxes, va="top", fontsize=11, color=INK_2, linespacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - .3 / fig.get_figheight()), h_pad=2.5)
    fig.savefig(paths.FIGURES / f"health_map_{slug}.png", dpi=150)
    plt.close(fig)


def zone_figure():
    with open(paths.TABLES / "health_by_zone.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["zone"] != "Total" and r["split"] != "buffer"]
    zones = list(dict.fromkeys(r["zone"] for r in rows))
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True)
    for ax, zone in zip(axes.flat, zones):
        mine = {r["season"]: r for r in rows if r["zone"] == zone}
        y, low, high = (np.array([float(mine[s][k]) for s in SEASONS]) for k in ("dense_pct", "dense_low", "dense_high"))
        ax.vlines(range(len(SEASONS)), low, high, color=STYLE["dense"][0], alpha=.35, lw=7)
        ax.plot(range(len(SEASONS)), y, color=STYLE["dense"][0], lw=2, marker="o", ms=8, mec="white", mew=1.5)
        for i, v in enumerate(y):
            below = high[i] > 88  # no room above the interval
            ax.annotate(f"{int(v + .5)} %", (i, low[i] if below else high[i]), xytext=(0, -5 if below else 5),
                        textcoords="offset points", ha="center", va="top" if below else "bottom", fontsize=10, color=INK)
        region, name = zone.split(": ", 1)
        name = {"ensenada de la Broa y centro de la Ciénaga": "Broa y centro de la Ciénaga",
                "Gran Humedal del Norte de Ciego de Ávila": "Gran Humedal del Norte"}.get(name, name)
        ax.set_title(f"{region}\n{name}", fontsize=10.5, color=INK, loc="left")
        ax.set(xlim=(-.35, len(SEASONS) - .65), ylim=(0, 100), xticks=range(len(SEASONS)), xticklabels=SEASONS,
               yticks=range(0, 101, 25))
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=INK_2)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("% del manglar que está tupido", color=INK_2)
    fig.suptitle("Zapata sigue tupida; en el norte, la parte tupida solo crece en el Gran Humedal después de 2019-20",
                 fontsize=13, color=INK, x=.02, ha="left")
    fig.text(.02, .015, "La franja es el intervalo del 95 % al remuestrear los bloques. Jardines del Rey: sus 3 bloques de prueba. "
             "2017-18 en el norte tiene bruma.", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, .04, 1, .97), h_pad=2)
    fig.savefig(paths.FIGURES / "health_by_zone.png", dpi=150)
    plt.close(fig)


def main():
    blocks = load_blocks()
    for region in dict.fromkeys(r["region"] for r in blocks):
        map_figure(region, "zapata" if "Zapata" in region else "norte", blocks)
    zone_figure()
    print("Done: 3 figures in reports/figures")


if __name__ == "__main__":
    main()
