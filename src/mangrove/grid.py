""" A block is one internal tile of the Sentinel-2 COG files: 1024 x 1024 pixels of 10 m
(10.24 km), in the UTM projection of its MGRS tile (zones 16, 17 or 18 for Cuba), so each
image band of a block is fetched with a single request.

Neighbouring Sentinel-2 tiles overlap by ~10 km. A block is kept only by the tile whose
100 km MGRS square contains its centre. Near a UTM zone edge a tile also reaches into the next
zone; there its blocks are dropped only where that zone has tiles of its own, because Sentinel-2
leaves some strips (e.g. just east of 84° W and 78° W) covered only by the western zone. This
leaves no gaps; strips of a few km still fall in two blocks, and owned() says in which of them each
place counts.
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds

from mangrove.download import s2_items

BLOCK = 1024  # pixels per side
RES = 10  # metres
SIZE = BLOCK * RES  # metres per side
TILE_PX = 10980  # pixels per side of a Sentinel-2 tile at 10 m


@dataclass(frozen=True)
class Block:
    tile: str  # MGRS tile, e.g. "17QME"
    row: int
    col: int
    epsg: int
    left: float  # upper-left corner, metres in the tile's UTM zone
    top: float

    @property
    def id(self):
        return f"{self.tile}_r{self.row:02d}_c{self.col:02d}"

    @property
    def crs(self):
        return f"EPSG:{self.epsg}"

    @property
    def bounds(self):
        return self.left, self.top - SIZE, self.left + SIZE, self.top

    @property
    def square(self):
        """Upper-left corner of the 100 km MGRS square of the block's tile, in metres of its UTM zone."""
        return round(self.left - self.col * SIZE, -5), round(self.top + self.row * SIZE, -5)

    def transform(self, res=RES):
        return from_origin(self.left, self.top, res, res)

    def lonlat_bounds(self):
        return transform_bounds(self.crs, "EPSG:4326", *self.bounds)

    def center_lonlat(self):
        lon, lat = transform(self.crs, "EPSG:4326", [self.left + SIZE / 2], [self.top - SIZE / 2])
        return lon[0], lat[0]


def zone_epsg(lon):
    """EPSG code of the UTM zone (northern hemisphere) of a longitude, or of each one in an array."""
    return 32601 + np.floor((np.asarray(lon) + 180) / 6).astype(int)


def tiles_in(bbox, datetime="2020-01-01/2020-02-29"):
    """Sentinel-2 tiles that intersect bbox (lon/lat): {tile: (epsg, left, top)}."""
    tiles = {}
    for item in s2_items(bbox=bbox, datetime=datetime):
        tile = item.properties["grid:code"].removeprefix("MGRS-")
        if tile not in tiles:
            t = item.assets["nir"].extra_fields["proj:transform"]
            epsg = int(item.properties["proj:code"].removeprefix("EPSG:"))  # pystac renames proj:epsg
            tiles[tile] = (epsg, t[2], t[5])
    return tiles


def blocks_for(tiles):
    """Blocks of the tiles {tile: (epsg, left, top)}, each place kept once (see above)."""
    squares = {(epsg, round(left, -5), round(top, -5)) for epsg, left, top in tiles.values()}

    def in_tiles_of(epsg, lons, lats):
        xs, ys = transform("EPSG:4326", f"EPSG:{epsg}", lons, lats)
        return all((epsg, math.floor(x / 1e5) * 1e5, math.ceil(y / 1e5) * 1e5) in squares for x, y in zip(xs, ys))

    n = -(-TILE_PX // BLOCK)
    blocks = []
    for tile, (epsg, left, top) in tiles.items():
        square_left, square_top = round(left, -5), round(top, -5)
        for row in range(n):
            for col in range(n):
                b = Block(tile, row, col, epsg, left + col * SIZE, top - row * SIZE)
                x, y = b.left + SIZE / 2, b.top - SIZE / 2
                if not (square_left <= x < square_left + 1e5 and square_top - 1e5 < y <= square_top):
                    continue
                zone = int(zone_epsg(b.center_lonlat()[0]))
                l, s, r, t = b.bounds
                if zone != epsg and in_tiles_of(zone, *transform(b.crs, "EPSG:4326", [l, r, l, r], [t, t, s, s])):
                    continue
                blocks.append(b)
    return blocks


@lru_cache(maxsize=None)
def _lonlat_bounds(block):
    return block.lonlat_bounds()


@lru_cache(maxsize=None)
def _transformer(src, dst):
    return Transformer.from_crs(src, dst, always_xy=True)


def _outside_square(block, x, y):
    left, top = block.square
    return ~((x >= left) & (x < left + 1e5) & (y > top - 1e5) & (y <= top))


def owned(block, blocks):
    """Pixels that count in block (BLOCK x BLOCK booleans), given the other blocks in use.

    Where blocks overlap, a place counts in one of them only: first in a block of the UTM zone of the
    place's longitude, then in the one whose tile's 100 km MGRS square holds the place, then in the
    one with the lowest id. Summing over the blocks in use counts each place once."""
    out = np.ones((BLOCK, BLOCK), bool)
    w, s, e, n = _lonlat_bounds(block)
    for other in blocks:
        ow, os_, oe, on = _lonlat_bounds(other)
        if other == block or ow >= e or oe <= w or os_ >= n or on <= s:
            continue
        # Window of the block's pixels that may lie inside the other block
        same_zone = other.epsg == block.epsg
        left, bottom, right, top = other.bounds if same_zone else transform_bounds(other.crs, block.crs, *other.bounds)
        c0, c1 = max(math.floor((left - block.left) / RES), 0), min(math.ceil((right - block.left) / RES), BLOCK)
        r0, r1 = max(math.floor((block.top - top) / RES), 0), min(math.ceil((block.top - bottom) / RES), BLOCK)
        if c0 >= c1 or r0 >= r1:
            continue
        x, y = np.meshgrid(block.left + (np.arange(c0, c1) + 0.5) * RES, block.top - (np.arange(r0, r1) + 0.5) * RES)
        if same_zone:
            ox, oy = x, y
            mine = theirs = 0
        else:
            ox, oy = _transformer(block.crs, other.crs).transform(x, y)
            zone = zone_epsg(_transformer(block.crs, "EPSG:4326").transform(x, y)[0])
            mine, theirs = 2 * (zone != block.epsg), 2 * (zone != other.epsg)
        ol, ob, or_, ot = other.bounds
        inside = (ox >= ol) & (ox < or_) & (oy > ob) & (oy <= ot)
        mine = mine + _outside_square(block, x, y)
        theirs = theirs + _outside_square(other, ox, oy)
        first = (theirs < mine) | ((theirs == mine) & (other.id < block.id))
        out[r0:r1, c0:c1] &= ~(inside & first)
    return out


def read_on_block(path, block, resampling, res=RES):
    """Band 1 of any raster (local path or URL) warped onto a block, at res metres."""
    n = SIZE // res
    with rasterio.open(path) as src, WarpedVRT(
        src, crs=block.crs, transform=block.transform(res), width=n, height=n, resampling=resampling
    ) as vrt:
        return vrt.read(1)
