"""Model inputs and labels of a block, as the model stages read them.

Inputs. The composite of a season (scripts/composites.py, paths.composite_path) holds the 6 Sentinel-2 bands of BANDS
as int16 reflectance x 10,000, with the scale in the GeoTIFF and NODATA where the block had no clear date, and a 7th
band, clear_dates. read() returns the 6 bands as float32 reflectance, NaN where missing. read_around() adds a margin
taken from the neighbouring blocks, for features that look at the surroundings of a pixel.

Label. labels/2020 (scripts/labels.py) holds 0 no mangrove, 1 mangrove (GMW and WorldCover agree), 2 only GMW and 3
only WorldCover. read() turns it into what the models learn from and are scored on: 1 mangrove, 0 no mangrove, and
IGNORE where the two maps disagree (2, 3), where an input is missing, and where the place counts in another block.

Counted once. Neighbouring Sentinel-2 tiles overlap by ~10 km, so a few blocks of blocks.csv cover the same ground
(8 pairs of the 49, each within one zone and split). counted() gives each pixel to the block whose centre is nearest
(on a tie, the lowest block id), so that a place weighs once in samples, scores and areas.
"""
import csv
from functools import lru_cache

import numpy as np
import rasterio
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window

from mangrove import paths
from mangrove.grid import BLOCK, RES, SIZE, Block

BANDS = ("blue", "green", "red", "nir", "swir16", "swir22")  # Sentinel-2 B02, B03, B04, B08, B11, B12
SEASONS = ("2017-18", "2019-20", "2024-25")  # dry seasons, 1 November to 30 April
SEASON = "2019-20"  # the season of the 2020 labels
NODATA = -32768
IGNORE = 255


def load_blocks(path=None):
    """Rows of blocks.csv (paths.BLOCKS_CSV by default), each with its Block under "block"."""
    with open(path or paths.BLOCKS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["block"] = Block(r["tile"], int(r["row"]), int(r["col"]), int(r["epsg"]), float(r["left"]), float(r["top"]))
    return rows


def owned(block, blocks):
    """Pixels of block (rows x cols) that count in it: all but those that another of blocks covers with its centre
    nearer to them."""
    centres = np.arange(BLOCK) * RES + RES / 2
    x, y = block.left + centres[None, :], block.top - centres[:, None]
    mine = (x - block.left - SIZE / 2) ** 2 + (y - block.top + SIZE / 2) ** 2
    out = np.ones((BLOCK, BLOCK), bool)
    for other in blocks:
        if other.id == block.id:
            continue
        left, bottom, right, top = transform_bounds(other.crs, block.crs, *other.bounds)
        if left >= block.left + SIZE or right <= block.left or bottom >= block.top or top <= block.top - SIZE:
            continue
        (ox,), (oy,) = transform(other.crs, block.crs, [other.left + SIZE / 2], [other.top - SIZE / 2])
        theirs = (x - ox) ** 2 + (y - oy) ** 2
        inside = (x > left) & (x < right) & (y > bottom) & (y < top)
        out &= ~(inside & ((theirs < mine) | ((theirs == mine) & (other.id < block.id))))
    return out


@lru_cache(maxsize=None)
def _blocks(path):
    return {r["block_id"]: r["block"] for r in load_blocks(path)}


@lru_cache(maxsize=None)
def _counted(block_id, path):
    blocks = _blocks(path)
    out = owned(blocks[block_id], list(blocks.values()))
    out.setflags(write=False)  # every call gets this same array: changing it in place would change it for all
    return out


def counted(block_id):
    """owned() for a block of blocks.csv, among all of them: True where a place counts in this block. The array is
    read-only, as it is shared by every call; copy it to change it."""
    return _counted(block_id, paths.BLOCKS_CSV)


def _reflectance(block_id, season, window=None):
    """The bands of BANDS of a composite, or of a window of it, as float32 reflectance with NaN where missing."""
    with rasterio.open(paths.composite_path(season, block_id)) as src:
        if src.descriptions[:len(BANDS)] != BANDS:
            raise ValueError(f"{block_id} {season}: bands {src.descriptions}, expected {BANDS} first")
        stored = src.read(list(range(1, len(BANDS) + 1)), window=window)
        scales = np.array(src.scales[:len(BANDS)], "float32")[:, None, None]
    return np.where(stored == NODATA, np.nan, stored * scales).astype("float32")


def read_around(block_id, margin, season=SEASON):
    """Inputs of a block with margin more pixels on each side: float32, bands x (BLOCK + 2 margin) x (BLOCK + 2
    margin), NaN where missing. The block's pixels are its own, as read() returns them; each pixel of the margin comes
    from the first block of blocks.csv that covers it with data. The blocks of a UTM zone share its 10 m grid, so
    their pixels are pasted as they are; a block of another zone is left out."""
    blocks = _blocks(paths.BLOCKS_CSV)
    me, n = blocks[block_id], BLOCK + 2 * margin
    out = np.full((len(BANDS), n, n), np.nan, "float32")
    out[:, margin:margin + BLOCK, margin:margin + BLOCK] = _reflectance(block_id, season)
    if margin == 0:
        return out
    margin_only = np.ones((n, n), bool)
    margin_only[margin:margin + BLOCK, margin:margin + BLOCK] = False
    for other in [b for b in blocks.values() if b.id != block_id and b.epsg == me.epsg]:
        col, row = (other.left - me.left) / RES + margin, (me.top - other.top) / RES + margin
        if col != round(col) or row != round(row):
            raise ValueError(f"{other.id} is not on the 10 m grid of {block_id}")
        col, row = int(col), int(row)
        c0, c1, r0, r1 = max(col, 0), min(col + BLOCK, n), max(row, 0), min(row + BLOCK, n)
        if c0 >= c1 or r0 >= r1:
            continue
        x = _reflectance(other.id, season, Window(c0 - col, r0 - row, c1 - c0, r1 - r0))
        part = out[:, r0:r1, c0:c1]  # a view: filling it fills out
        empty = np.isnan(part).any(0) & margin_only[r0:r1, c0:c1]
        part[:, empty] = x[:, empty]
    return out


def read(block_id, season=SEASON, label="2020"):
    """Inputs (float32, bands x rows x cols, NaN where missing) and label (uint8: 1, 0 or IGNORE) of a block. label is
    a layer of labels/: "2020" or a GMW layer such as "gmw_2020"."""
    x = _reflectance(block_id, season)
    with rasterio.open(paths.label_path(label, block_id)) as src:
        raw = src.read(1)
    y = np.where(raw <= 1, raw, IGNORE).astype("uint8")
    y[np.isnan(x).any(0) | ~counted(block_id)] = IGNORE
    return x, y
