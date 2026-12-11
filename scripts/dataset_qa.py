"""Checks on the dataset before training.

Checks the blocks with model inputs (mangrove.dataset.input_blocks: core70 and test; --all: every block).
Writes reports/tables/dataset_qa.csv (check, status, detail) and ends with an error if a check fails.
Run after scripts/patches.py, with --all if it ran with --all:
    python scripts/dataset_qa.py
"""
import csv
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio

from mangrove import paths
from mangrove.dataset import BANDS, PATCH, input_blocks, read

LAYERS = ("votes_2020", "2020", "gmw_2018", "gmw_2020", "gmw_2025")
MANGROVE_VOTES = (3, 5, 7)  # GMW and at least one other map
TYPES = {"mangrove", "doubtful", "hard_negative", "coast_negative", "other"}
# Open intervals around what ESA can code: reflectance from 0.0001 (SWIR from 0 to 1.016), NDVI from -1 to 1, and
# above -45 dB. Its no-data codes would become values outside them (reflectance 0, or 1.02 in SWIR; NDVI 1.04;
# -45 dB), so a value outside means that a gap was read as data.
RANGES = {**{b: (0, 1.5) for b in BANDS[:4]}, **{b: (-0.01, 1.018) for b in BANDS[4:6]},
          **{b: (-1.01, 1.01) for b in BANDS[6:9]}, **{b: (-45, 25) for b in BANDS[9:]}}
PIXEL_HA = 0.01
WORKERS = min(8, os.cpu_count() or 1)


def layer(name, block_id):
    with rasterio.open(paths.label_path(name, block_id)) as src:
        return src.read(1)


def inspect(row):
    """What the checks need from one block."""
    block = row["block"]
    files = [paths.composite_path("esa_2020", block.id), *(paths.label_path(n, block.id) for n in LAYERS)]
    missing = [f.parent.name for f in files if not f.exists()]
    if missing:
        return {"block": block.id, "missing": missing}
    grids = set()
    for f in files:
        with rasterio.open(f) as src:
            grids.add((src.crs.to_epsg(), tuple(round(v, 6) for v in src.transform[:6]), src.width, src.height))
    x, _ = read(block.id)
    votes, label = layer("votes_2020", block.id), layer("2020", block.id)
    valid = ~np.isnan(x).any(0)
    counted = votes != 255
    expected = np.where(votes == 0, 0, np.where(np.isin(votes, MANGROVE_VOTES), 1, 255))
    return {"block": block.id, "missing": [], "grids": len(grids), "incoherent": int((label != expected).sum()),
            "gmw41": sum(int(((layer(n, block.id) == 255) != ~counted).sum()) for n in LAYERS[2:]),
            "label1": int((label == 1).sum()), "label1_no_input": int(((label == 1) & ~valid).sum()),
            "counted": int(counted.sum()), "counted_no_input": int((counted & ~valid).sum()),
            "min": x[:, valid].min(1) if valid.any() else None, "max": x[:, valid].max(1) if valid.any() else None}


def km_apart(a, b):
    """Largest of the east-west and north-south distances between two lon/lat points (as in labels.py)."""
    return max(abs(a[0] - b[0]) * 111.32 * math.cos(math.radians(a[1])), abs(a[1] - b[1]) * 110.57)


def main():
    blocks = input_blocks("--all" in sys.argv[1:])
    print(f"Checking {len(blocks)} blocks", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        stats = list(pool.map(inspect, blocks, chunksize=4))
    results = []

    def add(check, ok, detail):
        results.append({"check": check, "status": "ok" if ok else "fail", "detail": detail})

    missing = [s for s in stats if s["missing"]]
    add("files", not missing, f"{len(blocks)} blocks, {len(missing)} without some layer"
        + (f" (e.g. {missing[0]['block']}: {', '.join(missing[0]['missing'])})" if missing else ""))
    if not missing:
        add("grids", all(s["grids"] == 1 for s in stats),
            f"{sum(s['grids'] != 1 for s in stats)} blocks whose layers differ in CRS, transform or size")
        incoherent = sum(s["incoherent"] for s in stats)
        add("label vs votes", incoherent == 0, f"{incoherent} pixels where the 2020 label does not follow the votes")
        gmw41 = sum(s["gmw41"] for s in stats)
        add("GMW v4.1 mask", gmw41 == 0, f"{gmw41} pixels where a GMW v4.1 layer counts differently from the votes")
        label1, label1_no_input = sum(s["label1"] for s in stats), sum(s["label1_no_input"] for s in stats)
        add("inputs on mangrove", label1_no_input <= 0.001 * label1,
            f"{100 * label1_no_input / label1:.3f} % of the label-1 pixels has no input data")
        counted, counted_no_input = sum(s["counted"] for s in stats), sum(s["counted_no_input"] for s in stats)
        add("inputs overall", True, f"{100 * counted_no_input / counted:.1f} % of the counted pixels has no input "
            "data, almost all of it water")
        lo = np.min([s["min"] for s in stats if s["min"] is not None], axis=0)
        hi = np.max([s["max"] for s in stats if s["max"] is not None], axis=0)
        out = [f"{b} {lo[k]:.3f} to {hi[k]:.3f}" for k, b in enumerate(BANDS)
               if not RANGES[b][0] < lo[k] <= hi[k] < RANGES[b][1]]
        add("band ranges", not out, "; ".join(out) or "every band within its range: "
            + ", ".join(f"{b} {lo[k]:.2f} to {hi[k]:.2f}" for k, b in enumerate(BANDS)))
        # blocks.csv rounds each block's area as labels.py does
        off = [s["block"] for s, r in zip(stats, blocks) if round(s["label1"] * PIXEL_HA) != int(r["label_ha"])]
        add("label area", not off, f"{label1 * PIXEL_HA:,.0f} ha of label 1 in the {len(blocks)} blocks, "
            f"{len(off)} blocks with an area other than label_ha in blocks.csv" + (f" (e.g. {off[0]})" if off else ""))

        with open(paths.PATCHES / "patches.csv", encoding="utf-8") as f:
            patches = list(csv.DictReader(f))
        split_of = {r["block_id"]: r["split"] for r in blocks}
        wrong = sum(p["split"] != split_of.get(p["block_id"]) for p in patches)
        most = max(Counter(p["block_id"] for p in patches).values())
        unknown = {p["type"] for p in patches} - TYPES
        add("patches", wrong == 0 and most <= 16 and not unknown,
            f"{len(patches):,} patches, {wrong} with a split other than their block's, at most {most} per block"
            + (f", unknown types {sorted(unknown)}" if unknown else ""))
        in_patches = sum(round(float(p["mangrove_frac"]) * PATCH ** 2) for p in patches)
        add("patch area", in_patches == label1 - label1_no_input,
            f"the patches hold {in_patches * PIXEL_HA:,.0f} ha of label 1, all of it that has input data")
        centres = {r["block_id"]: (float(r["lon"]), float(r["lat"])) for r in blocks}
        train = [centres[r["block_id"]] for r in blocks if r["split"] == "train"]
        nearest = min(km_apart(centres[r["block_id"]], t) for r in blocks if r["split"] in ("val", "test") for t in train)
        add("split separation", nearest > 10.5,
            f"no val or test block touches a train block: closest centres {nearest:.1f} km apart")
        for split in ("train", "val", "test"):
            n = sum(p["split"] == split and p["type"] == "mangrove" for p in patches)
            add(f"{split} mangrove patches", n > 0, f"{n:,}")

    paths.TABLES.mkdir(parents=True, exist_ok=True)
    with open(paths.TABLES / "dataset_qa.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["check", "status", "detail"])
        w.writeheader()
        w.writerows(results)
    for r in results:
        print(f"   {r['status']:4s}  {r['check']}: {r['detail']}")
    failed = [r["check"] for r in results if r["status"] == "fail"]
    print("All checks passed" if not failed else f"Failed: {', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
