"""Model inputs and labels of a block, and of the 256 x 256 patches cut from it.

A composite (paths.composite_path) holds the bands below as int16, with each band's scale in the
GeoTIFF metadata and NODATA where it has no data. read() and read_patch() return them in physical
units, NaN where missing, together with a label layer in which every pixel without all its inputs
becomes 255 (ignore).
"""
import csv

import numpy as np
import rasterio
from rasterio.windows import Window

from mangrove import paths
from mangrove.grid import Block

BANDS = ("blue", "green", "red", "nir", "swir16", "swir22",  # Sentinel-2 surface reflectance, 0-1
         "ndvi_p90", "ndvi_p50", "ndvi_p10",  # NDVI percentiles over the year
         "vv", "vh", "vh_vv")  # Sentinel-1 backscatter, dB
SCALES = (1e-4,) * 9 + (1e-2,) * 3  # physical value = stored value x scale
NODATA = -32768
PATCH = 256  # pixels per side of a patch
SEASON = "esa_2020"


def load_blocks():
    """Rows of data/processed/blocks.csv, each with its Block under "block"."""
    with open(paths.BLOCKS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["block"] = Block(r["tile"], int(r["row"]), int(r["col"]), int(r["epsg"]), float(r["left"]), float(r["top"]))
    return rows


def input_blocks(everything=False):
    """load_blocks() of the blocks that get model inputs: the core70 blocks, which hold 70 % of the mangrove and are
    the team's blocks for the composites of every season, plus every test block, so that models are also tested on
    the scattered mangrove outside core70. everything=True keeps every block."""
    rows = load_blocks()
    return rows if everything else [r for r in rows if r["core70"] == "1" or r["split"] == "test"]


def read(block_id, window=None, season=SEASON, label="2020"):
    """Inputs (float32, bands x rows x cols, NaN where missing) and label layer (uint8, 255 wherever an
    input is missing) of a block, or of a window of it."""
    with rasterio.open(paths.composite_path(season, block_id)) as src:
        stored = src.read(window=window)
        scales = np.array(src.scales, "float32")[:, None, None]
    x = np.where(stored == NODATA, np.nan, stored * scales).astype("float32")
    with rasterio.open(paths.label_path(label, block_id)) as src:
        y = src.read(1, window=window)
    y[np.isnan(x).any(0)] = 255
    return x, y


def read_patch(patch, season=SEASON, label="2020"):
    """read() for one row of data/processed/patches/patches.csv (block_id, and row and col of its
    upper-left pixel in the block)."""
    return read(patch["block_id"], Window(int(patch["col"]), int(patch["row"]), PATCH, PATCH), season, label)
