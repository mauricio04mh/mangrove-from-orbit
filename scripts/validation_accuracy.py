"""Accuracy of the maps, and mangrove area, from the labelled validation points.

Reads the sample (annotations/validation_points.csv and validation_strata.csv) and the labellers' sheets in
annotations/labels/, or in the folder given as argument. A point's reference is whether it is mangrove, when all its
labellers agree on that (at least two of them), or the cover in labels/adjudication.csv when they do not. Writes
reports/tables/validation_accuracy.csv: for all of Cuba and for the test region, the mapped area of GMW, WorldCover,
HGMF and the 2020 label, the mangrove area of the reference, and the overall, user's and producer's accuracy of each
map, with the half-width of their 95 % confidence intervals. Overall accuracy is over the sampled area: the pixels
within 1 km of the mangrove of some map. Estimates need at least two labelled points in every stratum.

    python scripts/validation_accuracy.py [labels folder]
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import load_blocks
from mangrove.validation import PIXEL_HA, assess, mapped, region

COVERS = ("mangrove", "swamp_forest", "other_vegetation", "water", "bare")
MANGROVE = {"mangrove"}  # covers that count as mangrove; add "swamp_forest" if the team decides that yana does
MAPS = ("gmw", "worldcover", "hgmf", "label")


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_sheet(path):
    """{point id: cover} of the rows of a sheet that have a cover. Spreadsheets set to Spanish save CSV with ';',
    and some in Windows encodings."""
    lines = path.read_bytes().decode("utf-8-sig", errors="replace").splitlines()
    out = {}
    if not lines:
        return out
    for row in csv.DictReader(lines, dialect=csv.Sniffer().sniff(lines[0], delimiters=",;")):
        cover = (row.get("cover") or "").strip().lower()
        if not cover:
            continue
        if cover not in COVERS:
            sys.exit(f"{path.name}, {row['id']}: unknown cover {cover!r}; use one of: {', '.join(COVERS)}")
        out[row["id"].strip()] = cover
    return out


def references(ids, folder):
    """Reference (True: mangrove) of the points that have one, the points whose labellers disagree and have no
    adjudication yet, and the share of agreement among the points with two labels or more (None if there are none)."""
    adjudication = folder / "adjudication.csv"
    sheets = [read_sheet(p) for p in sorted(folder.glob("*.csv")) if p != adjudication]
    decided = read_sheet(adjudication) if adjudication.exists() else {}
    said = defaultdict(list)
    for sheet in sheets:
        for pid, cover in sheet.items():
            said[pid].append(cover in MANGROVE)
    ref, pending = {}, []
    for pid in ids:
        if pid in decided:
            ref[pid] = decided[pid] in MANGROVE
        elif len(set(said[pid])) > 1:
            pending.append(pid)
        elif len(said[pid]) >= 2:
            ref[pid] = said[pid][0]
    double = [v for v in said.values() if len(v) >= 2]
    return ref, pending, sum(len(set(v)) == 1 for v in double) / len(double) if double else None


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.ANNOTATIONS / "labels"
    points = read_csv(paths.ANNOTATIONS / "validation_points.csv")
    strata = read_csv(paths.ANNOTATIONS / "validation_strata.csv")
    sizes = {f"{s['region']}/{s['stratum']}": int(s["pixels"]) for s in strata}
    ref, pending, agreement = references([p["id"] for p in points], folder)
    print(f"{len(ref)} of {len(points)} points have a reference; {len(pending)} need adjudication"
          + (f" ({', '.join(pending[:10])}{'...' if len(pending) > 10 else ''})" if pending else "")
          + (f"; labellers agree on {agreement:.0%} of the points labelled twice or more" if agreement is not None
             else ""))
    done = [p for p in points if p["id"] in ref]
    if not done:
        sys.exit("No point has a reference yet")

    in_block = defaultdict(list)
    for p in done:
        in_block[p["block_id"]].append(p)
    mapped_ha = {g: dict.fromkeys(MAPS, 0.0) for g in ("test", "rest")}
    at = {}  # votes at each point
    for r in load_blocks():
        with rasterio.open(paths.label_path("votes_2020", r["block_id"])) as src:
            votes = src.read(1)
        for name, mask in mapped(votes[votes != 255]).items():
            mapped_ha[region(r["split"])][name] += mask.sum() * PIXEL_HA
        for p in in_block[r["block_id"]]:
            at[p["id"]] = votes[int(p["row"]), int(p["col"])]
    stratum = np.array([f"{p['region']}/{p['stratum']}" for p in done])
    labelled = {h: int((stratum == h).sum()) for h in sizes}
    if min(labelled.values()) < 2:
        print("Strata with fewer than two labelled points, so no estimates yet: "
              + ", ".join(f"{h} ({n})" for h, n in labelled.items() if n < 2))
    reference = np.array([ref[p["id"]] for p in done])
    maps = mapped(np.array([at[p["id"]] for p in done]))
    in_test = np.array([p["region"] == "test" for p in done])

    rows = []
    for name, domain, regions in (("cuba", None, ("test", "rest")), ("test", in_test, ("test",))):
        for m in MAPS:
            row = {"region": name, "map": m, "points": int(len(done) if domain is None else domain.sum()),
                   "map_ha": round(sum(mapped_ha[g][m] for g in regions))}
            for key, (est, ci) in assess(reference, maps[m], stratum, sizes, domain).items():
                row[key], row[f"{key}_ci95"] = round(est, 4), round(ci, 4)
            rows.append(row)
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / "validation_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"   {r['region']:5s} {r['map']:10s} mapped {r['map_ha']:>9,} ha; reference {r['reference_ha']:>9,.0f} "
              f"± {r['reference_ha_ci95']:,.0f} ha; overall {r['overall']:.3f} ± {r['overall_ci95']:.3f}, "
              f"user's {r['users']:.3f} ± {r['users_ci95']:.3f}, "
              f"producer's {r['producers']:.3f} ± {r['producers_ci95']:.3f}")


if __name__ == "__main__":
    main()
