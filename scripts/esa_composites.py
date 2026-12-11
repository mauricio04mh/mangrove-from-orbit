"""ESA WorldCover 2020 composites on the label blocks.

ESA WorldCover published the yearly Sentinel-2 and Sentinel-1 composites that its 2020 map was made
from (CC BY 4.0). For each block with model inputs (mangrove.dataset.input_blocks: core70 and test)
this writes
  data/processed/composites/esa_2020/<block>.tif
with the 12 bands of mangrove.dataset.BANDS on the block's 10 m grid (bilinear), stored as int16:
  blue, green, red, nir       Sentinel-2 L2A median surface reflectance          x 10000
  swir16, swir22              Sentinel-2 median reflectance, B11 and B12 (20 m)  x 10000
  ndvi_p90, ndvi_p50, ndvi_p10  NDVI percentiles over the year                   x 10000
  vv, vh, vh_vv               Sentinel-1 median gamma0 and VH/VV ratio, dB       x 100
and -32768 where a band has no data (0.2 % of the pixels that count, almost all of them water).

Nothing is downloaded whole. ESA keeps the composites on AWS as cloud-optimised GeoTIFFs of 1 degree,
cut into internal tiles of 1024 x 1024 pixels, and the bucket serves byte ranges, so GDAL fetches only
the internal tiles under each block and nothing is kept in data/raw. One process builds all the blocks
centred in a 1-degree tile, one neighbour after another, and its cache serves the internal tiles that
neighbours share. data/remote_manifest.csv pins the size and ETag of each file (python
scripts/manifest.py --check).

Run from the repository root after scripts/labels.py:
    python scripts/esa_composites.py         core70 and test blocks
    python scripts/esa_composites.py --all   every block
Existing files are not written again, so an interrupted run goes on where it stopped.
"""
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from mangrove import paths
from mangrove.dataset import BANDS, NODATA, SCALES, input_blocks
from mangrove.download import HEADERS, head
from mangrove.grid import BLOCK

URL = "https://esa-worldcover-s{sensor}.s3.eu-central-1.amazonaws.com/{folder}/2020/{lat}/{name}"
# ESA product: Sentinel (1 or 2), its folder in the bucket and its bands in file order
PRODUCTS = {"S2RGBNIR": (2, "rgbnir", ("red", "green", "blue", "nir")),
            "SWIR": (2, "swir", ("swir16", "swir22")),
            "NDVI": (2, "ndvi", ("ndvi_p90", "ndvi_p50", "ndvi_p10")),
            "S1VVVHratio": (1, "vvvhratio", ("vv", "vh", "vh_vv"))}
GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",  # open a file without listing the bucket
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            # One range after another, through a cache big enough for what the next blocks of a group share
            # (parallel ranges skip the cache: 5.4 GB read for the 233 core70 and test blocks instead of 3.5)
            "GDAL_HTTP_MULTIRANGE": "SERIAL", "CPL_VSIL_CURL_CACHE_SIZE": str(128 << 20),
            "GDAL_HTTP_USERAGENT": HEADERS["User-Agent"],
            "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2"}
WORKERS = min(8, os.cpu_count() or 1)


def tiles_of(block):
    """1-degree tiles a block touches, named after their lower-left corner (e.g. N21W080)."""
    w, s, e, n = block.lonlat_bounds()
    return [f"N{lat:02d}W{-lon:03d}" for lon in range(math.floor(w), math.floor(e) + 1)
            for lat in range(math.floor(s), math.floor(n) + 1)]


def file_name(tile, product):
    return f"ESA_WorldCover_10m_2020_v100_{tile}_{product}.tif"


def url(tile, product):
    sensor, folder, _ = PRODUCTS[product]
    return URL.format(sensor=sensor, folder=folder, lat=tile[:3], name=file_name(tile, product))


def remote_files(blocks):
    """{(tile, product): (url, bytes, etag)} of the files of the tiles the blocks touch. ESA has no tile where
    there is only sea."""
    keys = sorted({(tile, product) for b in blocks for tile in tiles_of(b) for product in PRODUCTS})
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(lambda key: head(url(*key)), keys))
    return {key: (url(*key), *f) for key, f in zip(keys, found) if f}


def groups_of(blocks):
    """Blocks by the 1-degree tile of their centre, largest group first, each group in rows of 0.1 degrees from
    north to south and from west to east."""
    def place(block):
        lon, lat = block.center_lonlat()
        return math.floor(lon), math.floor(lat), -round(lat, 1), lon

    groups = defaultdict(list)
    for block in sorted(blocks, key=place):
        groups[place(block)[:2]].append(block)
    return sorted(groups.values(), key=len, reverse=True)


def build(group, files):
    for block in group:
        composite(block, files)
    return len(group)


def composite(block, files):
    path = paths.composite_path("esa_2020", block.id)
    if path.exists():
        return
    out = np.full((len(BANDS), BLOCK, BLOCK), NODATA, "int16")
    with rasterio.Env(**GDAL_ENV):
        for tile in tiles_of(block):
            for product, (_, _, names) in PRODUCTS.items():
                if (tile, product) not in files:
                    continue
                with rasterio.open("/vsicurl/" + files[tile, product][0]) as src:
                    for k, name in enumerate(names):
                        # Band by band: each band has its own gaps (vh_vv many more than vv and vh), and a warp of
                        # several bands would interpolate across the gaps of one band where the others have data.
                        # It costs no extra reads: each internal tile holds every band, and GDAL keeps it cached.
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
    blocks = [r["block"] for r in input_blocks("--all" in sys.argv[1:])]
    files = remote_files(blocks)
    print(f"ESA WorldCover composites of {len(blocks)} blocks, read from {len(files)} files on AWS "
          f"({sum(f[1] for f in files.values()) / 1e9:.1f} GB, of which only the parts under the blocks)", flush=True)
    done = 0
    with ProcessPoolExecutor(WORKERS) as pool:
        for n in pool.map(partial(build, files=files), groups_of(blocks)):
            done += n
            print(f"   blocks {done}/{len(blocks)}", flush=True)
    size = sum(paths.composite_path("esa_2020", b.id).stat().st_size for b in blocks)
    print(f"Done: {len(blocks)} blocks, {size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
