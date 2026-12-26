"""Elevation of the blocks, for the Random Forest.

Writes, for each block of data/processed/blocks.csv:
  data/processed/dem/<block>.tif   float32 metres above the EGM2008 geoid on the block's 10 m grid, NaN where no
                                   DEM tile covers the pixel

The source is the Copernicus DEM GLO-30, 1 arc second (~30 m), interpolated bilinearly onto 10 m. It is a surface
model from TanDEM-X radar of 2011-2015: over forest it measures the top of the canopy, not the ground, so over
mangrove it holds the height of the trees above a ground that is near sea level. It is one map for every season.

Run from the repository root with the project environment active:
    python scripts/dem.py
Existing files are neither downloaded nor written again, so it can be re-run after an interruption. Downloads (free,
no account): the 4 tiles of 1 x 1 degree that the blocks touch, ~0.1 GB from AWS, kept in data/raw/dem/.
"""
import math

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.warp import reproject

from mangrove import paths
from mangrove.dataset import load_blocks
from mangrove.download import fetch
from mangrove.grid import BLOCK

BUCKET = "https://copernicus-dem-30m.s3.amazonaws.com"
PAD = 0.002  # degrees read around a block, so that the bilinear interpolation has neighbours at its edges


def tile_name(lon, lat):
    """Name of the tile whose south-west corner is at (lon, lat), whole degrees."""
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def tiles_of(block):
    """Names of the tiles that the block, with PAD around it, touches."""
    w, s, e, n = block.lonlat_bounds()
    return {tile_name(lon, lat) for lon in range(math.floor(w - PAD), math.floor(e + PAD) + 1)
            for lat in range(math.floor(s - PAD), math.floor(n + PAD) + 1)}


def to_edge(v, origin, step, up):
    """The line of the grid origin + k step (k whole) nearest to v at or above it (up) or at or below it."""
    k = (v - origin) / step
    return origin + (math.ceil(k) if up else math.floor(k)) * step


def elevation_on_block(tile_paths, block):
    """The tiles, mosaicked around the block and interpolated onto its grid."""
    w, s, e, n = block.lonlat_bounds()
    out = np.full((BLOCK, BLOCK), np.nan, "float32")
    if not tile_paths:
        return out
    sources = [rasterio.open(p) for p in tile_paths]
    try:
        # merge copies the nearest pixel onto a grid that starts at the bounds it is given, so the bounds go out to
        # pixel edges of the tiles, which all lie on one grid of 1 arc second; otherwise the DEM would shift by up
        # to half a pixel
        g = sources[0].transform
        bounds = (to_edge(w - PAD, g.c, g.a, False), to_edge(s - PAD, g.f, -g.e, False),
                  to_edge(e + PAD, g.c, g.a, True), to_edge(n + PAD, g.f, -g.e, True))
        mosaic, transform = merge(sources, bounds=bounds, nodata=np.nan, dtype="float32")
        crs = sources[0].crs
    finally:
        for src in sources:
            src.close()
    reproject(mosaic[0], out, src_transform=transform, src_crs=crs, src_nodata=np.nan, dst_transform=block.transform(),
              dst_crs=block.crs, dst_nodata=np.nan, resampling=Resampling.bilinear, tolerance=0)  # exact coordinates
    return out


def write(path, array, block):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with rasterio.open(part, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=1, dtype="float32", nodata=np.nan,
                       crs=block.crs, transform=block.transform(), compress="deflate", predictor=3, tiled=True,
                       blockxsize=256, blockysize=256) as dst:
        dst.write(array, 1)
        dst.set_band_description(1, "elevation")
        dst.update_tags(source="Copernicus DEM GLO-30 (DSM), bilinear to 10 m", units="m", vertical_datum="EGM2008")
    part.replace(path)


def main():
    blocks = [r["block"] for r in load_blocks()]
    todo = [b for b in blocks if not paths.dem_path(b.id).exists()]
    print(f"{len(blocks) - len(todo)} of {len(blocks)} blocks already done")
    if not todo:
        return
    listed = set(fetch(f"{BUCKET}/tileList.txt", paths.RAW / "dem" / "tileList.txt").read_text().split())
    names = sorted(set().union(*(tiles_of(b) for b in todo)) & listed)  # tiles of open sea do not exist
    print(f"1/2 {len(names)} DEM tiles")
    tiles = {n: fetch(f"{BUCKET}/{n}/{n}.tif", paths.RAW / "dem" / f"{n}.tif") for n in names}
    print(f"2/2 Elevation of {len(todo)} blocks")
    for b in todo:
        elevation = elevation_on_block([tiles[n] for n in sorted(tiles_of(b) & tiles.keys())], b)
        write(paths.dem_path(b.id), elevation, b)
        print(f"   {b.id}: {np.nanmin(elevation):6.1f} to {np.nanmax(elevation):6.1f} m, "
              f"{np.isnan(elevation).mean():.1%} without DEM")


if __name__ == "__main__":
    main()
