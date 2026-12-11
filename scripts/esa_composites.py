"""ESA WorldCover 2020 composites on the label blocks.

ESA WorldCover published the yearly Sentinel-2 and Sentinel-1 composites that its 2020 map was made
from (CC BY 4.0). For every block in data/processed/blocks.csv this writes
  data/processed/composites/esa_2020/<block>.tif
with the 12 bands of mangrove.dataset.BANDS on the block's 10 m grid (bilinear), stored as int16:
  blue, green, red, nir       Sentinel-2 L2A median surface reflectance          x 10000
  swir16, swir22              Sentinel-2 median reflectance, B11 and B12 (20 m)  x 10000
  ndvi_p90, ndvi_p50, ndvi_p10  NDVI percentiles over the year                   x 10000
  vv, vh, vh_vv               Sentinel-1 median gamma0 and VH/VV ratio, dB       x 100
and -32768 where a band has no data (0.2 % of the pixels that count, almost all of them water).

Run from the repository root after scripts/labels.py:
    python scripts/esa_composites.py
Downloads ~17 GB from ESA's public bucket on AWS (four products of each 1-degree tile the blocks touch)
and writes ~8.5 GB (6 min with 8 processes). Existing files are neither downloaded nor written again.
"""
import math
import os
import urllib.error
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from mangrove import paths
from mangrove.dataset import BANDS, NODATA, SCALES, load_blocks
from mangrove.download import fetch
from mangrove.grid import BLOCK

URL = "https://esa-worldcover-s{sensor}.s3.eu-central-1.amazonaws.com/{folder}/2020/{lat}/{name}"
# ESA product: Sentinel (1 or 2), its folder in the bucket and its bands in file order
PRODUCTS = {"S2RGBNIR": (2, "rgbnir", ("red", "green", "blue", "nir")),
            "SWIR": (2, "swir", ("swir16", "swir22")),
            "NDVI": (2, "ndvi", ("ndvi_p90", "ndvi_p50", "ndvi_p10")),
            "S1VVVHratio": (1, "vvvhratio", ("vv", "vh", "vh_vv"))}
RAW = paths.RAW / "esa_composites"
WORKERS = min(8, os.cpu_count() or 1)


def tiles_of(block):
    """1-degree tiles a block touches, named after their lower-left corner (e.g. N21W080)."""
    w, s, e, n = block.lonlat_bounds()
    return [f"N{lat:02d}W{-lon:03d}" for lon in range(math.floor(w), math.floor(e) + 1)
            for lat in range(math.floor(s), math.floor(n) + 1)]


def file_name(tile, product):
    return f"ESA_WorldCover_10m_2020_v100_{tile}_{product}.tif"


def download(tile):
    """The four products of a tile. ESA has no tile where there is only sea."""
    for product, (sensor, folder, _) in PRODUCTS.items():
        name = file_name(tile, product)
        try:
            fetch(URL.format(sensor=sensor, folder=folder, lat=tile[:3], name=name), RAW / name)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise


def composite(block):
    path = paths.composite_path("esa_2020", block.id)
    if path.exists():
        return
    out = np.full((len(BANDS), BLOCK, BLOCK), NODATA, "int16")
    for tile in tiles_of(block):
        for product, (_, _, names) in PRODUCTS.items():
            if not (RAW / file_name(tile, product)).exists():
                continue
            with rasterio.open(RAW / file_name(tile, product)) as src:
                for k, name in enumerate(names):
                    # Band by band: each band has its own gaps (vh_vv many more than vv and vh), and a warp of
                    # several bands would interpolate across the gaps of one band where the others have data.
                    nodata = src.nodatavals[k]
                    data = np.full((BLOCK, BLOCK), nodata, src.dtypes[k])
                    reproject(rasterio.band(src, k + 1), data, src_nodata=nodata, dst_nodata=nodata,
                              dst_crs=block.crs, dst_transform=block.transform(), resampling=Resampling.bilinear)
                    # ESA's no-data code lies outside the valid values, so no mean of them equals it
                    valid = data != nodata
                    b = BANDS.index(name)
                    value = data[valid] * src.scales[k] + src.offsets[k]
                    out[b][valid] = np.clip(np.round(value / SCALES[b]), -32767, 32767)
    write(path, out, block)


def write(path, array, block):
    """12-band GeoTIFF of a block, written under another name first so that an interrupted run leaves
    no partial file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with rasterio.open(part, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=len(BANDS), dtype="int16",
                       crs=block.crs, transform=block.transform(), nodata=NODATA, compress="deflate", predictor=2,
                       tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.write(array)
        dst.scales = SCALES
        dst.offsets = (0.0,) * len(BANDS)
        for i, name in enumerate(BANDS, 1):
            dst.set_band_description(i, name)
    part.replace(path)


def main():
    blocks = [r["block"] for r in load_blocks()]
    tiles = sorted({t for b in blocks for t in tiles_of(b)})
    print(f"1/2 ESA WorldCover composites (AWS), {len(tiles)} tiles of 1 degree", flush=True)
    for i, tile in enumerate(tiles, 1):
        download(tile)
        print(f"   {i}/{len(tiles)} {tile}", flush=True)
    print(f"2/2 Composites of {len(blocks)} blocks", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, _ in enumerate(pool.map(composite, blocks, chunksize=4), 1):
            if i % max(len(blocks) // 10, 1) == 0 or i == len(blocks):
                print(f"   blocks {i}/{len(blocks)}", flush=True)
    size = sum(p.stat().st_size for p in (paths.COMPOSITES / "esa_2020").glob("*.tif"))
    print(f"Done: {len(blocks)} blocks, {size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
