""" A block is one internal tile of the Sentinel-2 COG files: 1024 x 1024 pixels of 10 m
(10.24 km), in the UTM projection of its MGRS tile (zones 16, 17 or 18 for Cuba), so each
image band of a block is fetched with a single request.

Neighbouring Sentinel-2 tiles overlap by ~10 km. A block is kept only by the tile whose
100 km MGRS square contains its centre. Near a UTM zone edge a tile also reaches into the next
zone; there its blocks are dropped only where that zone has tiles of its own, because Sentinel-2
leaves some strips (e.g. just east of 84° W and 78° W) covered only by the western zone. This
leaves no gaps; strips of a few km still fall in two blocks.
"""
import math
from dataclasses import dataclass

import rasterio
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

    def transform(self, res=RES):
        return from_origin(self.left, self.top, res, res)

    def lonlat_bounds(self):
        return transform_bounds(self.crs, "EPSG:4326", *self.bounds)

    def center_lonlat(self):
        lon, lat = transform(self.crs, "EPSG:4326", [self.left + SIZE / 2], [self.top - SIZE / 2])
        return lon[0], lat[0]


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
                zone = 32600 + int((b.center_lonlat()[0] + 180) // 6) + 1
                l, s, r, t = b.bounds
                if zone != epsg and in_tiles_of(zone, *transform(b.crs, "EPSG:4326", [l, r, l, r], [t, t, s, s])):
                    continue
                blocks.append(b)
    return blocks


def read_on_block(path, block, resampling, res=RES):
    """Band 1 of any raster (local path or URL) warped onto a block, at res metres."""
    n = SIZE // res
    with rasterio.open(path) as src, WarpedVRT(
        src, crs=block.crs, transform=block.transform(res), width=n, height=n, resampling=resampling
    ) as vrt:
        return vrt.read(1)
