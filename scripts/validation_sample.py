"""Validation sample.

Draws, once, the stratified random sample of pixels that people label by hand to measure the accuracy of the maps
and models and the mangrove area of Cuba (strata in mangrove.validation, protocol in docs/validation.md). Writes:
  annotations/validation_points.csv    id, position (lon, lat; block, row, col), region and stratum of each point.
                                       It tells what the maps say: labellers must not open it.
  annotations/validation_strata.csv    pixels, area, assumed share of mangrove and points of each stratum
  annotations/validation_points.kml    the points with their 10 m pixel and 3 x 3 window, in a folder per labeller
  annotations/labels/labeller_<k>.csv  the sheet of each labeller: the pilot points, which everyone labels, and
                                       their share of the rest, which two people label
and reports/tables/validation_dry_run.csv, which treats each map as if it were the truth to check the sample and
the estimators before anyone labels.

Run from the repository root after scripts/labels.py:
    python scripts/validation_sample.py
Labels refer to the ids of the sample, so it is not drawn again over an existing one unless given --force.
"""
import csv
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio
from rasterio.warp import transform

from mangrove import paths
from mangrove.dataset import load_blocks
from mangrove.grid import BLOCK
from mangrove.validation import PIXEL_HA, STRATA, assess, mapped, region, strata

POINTS = {"test": 200, "rest": 500}  # the test region gets more than its share, to assess models there
MINIMUM = 30  # points per stratum
ASSUMED = np.array([0.95, 0.70, 0.35, 0.05, 0.02])  # share of mangrove assumed in each stratum, for the allocation
SEED = 2020
LABELLERS, PILOT = 5, 50
SHEET = ("id", "lon", "lat", "cover", "confidence", "image_date", "homogeneous_3x3", "notes")
WORKERS = min(8, os.cpu_count() or 1)
BLOCKS = []


def start_worker():
    BLOCKS.extend(r["block"] for r in load_blocks())


def count(block):
    """Pixels of a block in each stratum code (0 also counts the pixels that do not count in the block), and the
    pixels that count, by their votes."""
    with rasterio.open(paths.label_path("votes_2020", block.id)) as src:
        votes = src.read(1)
    return np.bincount(strata(block, BLOCKS).ravel(), minlength=len(STRATA) + 1), np.bincount(
        votes[votes != 255], minlength=8)


def locate(task):
    """Row, column and votes of the pixels picked in a block, given as (stratum code, rank among the block's
    pixels of that stratum, in reading order)."""
    block, picks = task
    codes = strata(block, BLOCKS)
    with rasterio.open(paths.label_path("votes_2020", block.id)) as src:
        votes = src.read(1)
    where = {code: np.flatnonzero(codes == code) for code in {c for c, _ in picks}}
    return [(code, *divmod(int(where[code][rank]), BLOCK), int(votes.flat[where[code][rank]]))
            for code, rank in picks]


def allocate(pixels, points):
    """Neyman allocation of a region's points over its strata, in proportion to their pixels times the standard
    deviation of mangrove under the assumed shares, with at least MINIMUM points per stratum."""
    w = pixels * np.sqrt(ASSUMED * (1 - ASSUMED))
    n, fixed = np.zeros(len(w)), pixels == 0
    while True:
        free = ~fixed & (pixels > 0)
        n[free] = (points - MINIMUM * (fixed & (pixels > 0)).sum()) * w[free] / w[free].sum()
        n[fixed & (pixels > 0)] = MINIMUM
        low = free & (n < MINIMUM)
        if not low.any():
            break
        fixed |= low
    whole = np.floor(n).astype(int)
    whole[np.argsort(whole - n)[: points - whole.sum()]] += 1  # largest remainders first
    return whole


def expected_ci(pixels, points, regions):
    """Half-width of the 95 % confidence interval of the mangrove area (ha) in some regions, with the assumed
    shares of mangrove."""
    var = sum((pixels[g] * PIXEL_HA) ** 2 * ASSUMED * (1 - ASSUMED) / np.maximum(points[g], 1) for g in regions)
    return 1.96 * np.sqrt(var.sum()), sum((pixels[g] * PIXEL_HA * ASSUMED).sum() for g in regions)


def lonlat(block, rows, cols):
    """Longitude and latitude of points of a block given in pixels (fractional: 0.5 is the middle of a pixel)."""
    x, y = block.transform() * (np.asarray(cols, float), np.asarray(rows, float))
    return transform(block.crs, "EPSG:4326", np.atleast_1d(x), np.atleast_1d(y))


def square(block, row, col, half):
    """KML ring around the (2 * half + 1) pixels square centred on a pixel."""
    r0, r1, c0, c1 = row - half, row + half + 1, col - half, col + half + 1
    lon, lat = lonlat(block, [r0, r0, r1, r1, r0], [c0, c1, c1, c0, c0])
    return " ".join(f"{x:.7f},{y:.7f},0" for x, y in zip(lon, lat))


def placemark(p, block):
    rings = "".join(f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{square(block, p['row'], p['col'], h)}"
                    "</coordinates></LinearRing></outerBoundaryIs></Polygon>" for h in (0, 1))
    return (f"<Placemark><name>{p['id']}</name><styleUrl>#point</styleUrl><MultiGeometry><Point><coordinates>"
            f"{p['lon']},{p['lat']},0</coordinates></Point>{rings}</MultiGeometry></Placemark>")


def write_kml(path, folders, blocks):
    style = ('<Style id="point"><IconStyle><scale>0.5</scale></IconStyle><LabelStyle><scale>0.8</scale></LabelStyle>'
             '<LineStyle><color>ff00ffff</color><width>1.5</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle>'
             '</Style>')
    body = "".join(f"<Folder><name>{name}</name>{''.join(placemark(p, blocks[p['block_id']]) for p in points)}</Folder>"
                   for name, points in folders)
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                    f"<name>Validación del manglar de Cuba, 2020</name>{style}{body}</Document></kml>\n",
                    encoding="utf-8")


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def dry_run(points, sizes, votes_by_region, outside):
    """Treats each map as the truth at the points, and compares what the sample then estimates (the map's area, and
    the accuracy of the 2020 label against it) with the exact values from all the pixels."""
    stratum = np.array([f"{p['region']}/{p['stratum']}" for p in points])
    at = mapped(np.array([p["votes"] for p in points]))
    in_test = np.array([p["region"] == "test" for p in points])
    rows = []
    for truth in ("gmw", "worldcover", "hgmf"):
        for name, regions, domain in (("cuba", ("test", "rest"), None), ("test", ("test",), in_test)):
            counts = sum(votes_by_region[g] for g in regions)
            sampled = counts.sum() - sum(outside[g] for g in regions)  # pixels within 1 km of some map's mangrove
            v = np.arange(8)
            t, m = mapped(v)[truth], mapped(v)["label"]
            exact = {"reference_ha": counts[t].sum() * PIXEL_HA,
                     "overall": ((counts[t & m]).sum() + (counts[~t & ~m]).sum() - (counts.sum() - sampled)) / sampled,
                     "users": counts[t & m].sum() / counts[m].sum(), "producers": counts[t & m].sum() / counts[t].sum()}
            for measure, (est, ci) in assess(at[truth], at["label"], stratum, sizes, domain).items():
                rows.append({"truth": truth, "region": name, "measure": measure, "exact": round(exact[measure], 4),
                             "estimate": round(est, 4), "ci95": round(ci, 4),
                             "inside": "yes" if abs(est - exact[measure]) <= ci else "no"})
    return rows


def main():
    out = paths.ANNOTATIONS / "validation_points.csv"
    if out.exists() and "--force" not in sys.argv:
        sys.exit(f"{out.relative_to(paths.ROOT)} exists and labels refer to it; use --force to draw a new sample")
    rows = load_blocks()
    blocks = {r["block_id"]: r["block"] for r in rows}
    print(f"1/3 Strata of {len(rows)} blocks", flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=start_worker) as pool:
        counts = list(pool.map(count, [r["block"] for r in rows], chunksize=4))
    regions = [region(r["split"]) for r in rows]
    pixels = {g: sum(c[1:] for (c, _), rg in zip(counts, regions) if rg == g) for g in POINTS}
    votes_by_region = {g: sum(v for (_, v), rg in zip(counts, regions) if rg == g) for g in POINTS}
    outside = {g: votes_by_region[g].sum() - pixels[g].sum() for g in POINTS}  # beyond 1 km: not sampled
    points_per = {g: allocate(pixels[g], POINTS[g]) for g in POINTS}

    print("2/3 Points", flush=True)
    rng = np.random.default_rng(SEED)
    picks = {}  # block index: [(stratum code, rank)]
    for g in POINTS:
        idx = np.array([i for i, rg in enumerate(regions) if rg == g])
        for k in range(len(STRATA)):
            per_block = np.array([counts[i][0][k + 1] for i in idx])
            ends = np.cumsum(per_block)
            for j in np.sort(rng.choice(ends[-1], points_per[g][k], replace=False)):
                b = np.searchsorted(ends, j, side="right")
                picks.setdefault(idx[b], []).append((k + 1, int(j - (ends[b] - per_block[b]))))
    order = sorted(picks)
    with ProcessPoolExecutor(WORKERS, initializer=start_worker) as pool:
        located = list(pool.map(locate, [(rows[i]["block"], picks[i]) for i in order]))
    points = []
    for i, found in zip(order, located):
        block = rows[i]["block"]
        for code, row, col, votes in found:
            lon, lat = lonlat(block, [row + 0.5], [col + 0.5])
            points.append({"lon": round(lon[0], 6), "lat": round(lat[0], 6), "block_id": block.id, "row": row,
                           "col": col, "region": regions[i], "stratum": STRATA[code - 1], "votes": votes})
    points = [points[k] for k in rng.permutation(len(points))]
    for n, p in enumerate(points, 1):
        p["id"] = f"P{n:04d}"

    print("3/3 Files", flush=True)
    write_csv(out, points, ["id", "lon", "lat", "block_id", "row", "col", "region", "stratum"])
    write_csv(paths.ANNOTATIONS / "validation_strata.csv",
              [{"region": g, "stratum": s, "pixels": int(pixels[g][k]), "area_ha": round(pixels[g][k] * PIXEL_HA),
                "assumed_mangrove": ASSUMED[k], "points": int(points_per[g][k])}
               for g in POINTS for k, s in enumerate(STRATA)])
    pairs = list(itertools.combinations(range(1, LABELLERS + 1), 2))
    sheets = {k: [] for k in range(1, LABELLERS + 1)}
    for n, p in enumerate(points):
        for k in (sheets if n < PILOT else pairs[(n - PILOT) % len(pairs)]):
            sheets[k].append(p)
    for k, sheet in sheets.items():
        write_csv(paths.ANNOTATIONS / "labels" / f"labeller_{k}.csv", sheet, SHEET)
    write_kml(paths.ANNOTATIONS / "validation_points.kml",
              [(f"Piloto: {points[0]['id']} a {points[PILOT - 1]['id']} (todas las personas)", points[:PILOT])]
              + [(f"Persona {k}", sheet[PILOT:]) for k, sheet in sheets.items()], blocks)
    sizes = {f"{g}/{s}": int(pixels[g][k]) for g in POINTS for k, s in enumerate(STRATA)}
    dry = dry_run(points, sizes, votes_by_region, outside)
    write_csv(paths.TABLES / "validation_dry_run.csv", dry)

    for g in POINTS:
        print(f"   {g}: " + ", ".join(f"{s} {pixels[g][k] * PIXEL_HA:,.0f} ha / {points_per[g][k]} points"
                                      for k, s in enumerate(STRATA)) + f"; beyond 1 km {outside[g] * PIXEL_HA:,.0f} ha")
    for name, regs in (("Cuba", ("test", "rest")), ("test region", ("test",))):
        ci, area = expected_ci(pixels, points_per, regs)
        print(f"   Expected 95 % CI of the mangrove area of {name}, with the assumed shares: "
              f"{area:,.0f} ± {ci:,.0f} ha ({ci / area:.1%})")
    inside = sum(r["inside"] == "yes" for r in dry)
    print(f"   Dry run: {inside} of {len(dry)} estimates hold the exact value in their 95 % interval")
    print(f"Done: {len(points)} points, {PILOT} of them in the pilot; {len(sheets[1])} points per labeller")


if __name__ == "__main__":
    main()
