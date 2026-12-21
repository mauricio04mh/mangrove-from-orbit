"""Own composites of 2018 and 2025, built from independent sources and validated against the
official ESA 2020 composite in scripts/calibrar_compuestos.py (VV r=0.994, VH r=0.992 after a linear
correction). Writes data/processed/composites/own_<year>/<block>.tif in the same 12-band format as
esa_composites.py (mangrove.dataset.BANDS), so mangrove.dataset.read() works on it unmodified.

Sources:
  Sentinel-2  Earth Search (sentinel-2-c1-l2a): median reflectance of the year's scenes with SCL in
              (4, 5, 6) (vegetation, bare soil, water); NDVI percentiles (p90, p50, p10) over the
              same scenes.
  Sentinel-1  Microsoft Planetary Computer (sentinel-1-rtc): median gamma0 VV and VH (dB) of the
              year's scenes, corrected to ESA's scale with the fit from calibrar_compuestos.py.
  vh_vv is recomputed from the corrected vv and vh (a ratio in dB is their difference), not read
  from any source.

A scene whose read fails (network hiccup, truncated tile) is skipped rather than failing the block;
scripts/calibrar_compuestos.py found this to be rare and not tied to any particular year.

One block-year takes ~7 min one at a time (measured: 17QME_r04_c03, 2018, 57 S1 scenes + 27 S2
scenes x 7 bands, 438 s). Building several blocks at once (tried: 5 processes x 4 threads) made it
much *slower* instead of faster (one block took 97-185 min under that load) -- at the time read as
the free STAC services throttling concurrent load harder than they reward it. That test ran over a
home connection later found to be funneled through a VPN that piled up stalled connections under
load (see own_composites_status.py history / the dataset card); it may say more about that link than
about the services themselves. --parallel N (default 1, the behavior above) lets a run try more than
one block at a time -- worth a quick retest on a host with real bandwidth before trusting either
finding.

Several network calls here (STAC searches, planetary_computer's SAS token fetch, GDAL's own HTTP
reads) can in principle hang forever on a connection a laptop sleep/wake broke, no matter how many
of them we find and give an explicit timeout -- Python's DNS resolution alone has none, timeout=
kwarg or not. So each block-year actually runs in its *own subprocess*, with a hard wall-clock
HARD_TIMEOUT enforced by the OS (subprocess.run(..., timeout=...), which kills -9 on expiry): no
matter where it gets stuck, it dies on schedule and is retried on the next run. That subsumes the
in-process timeouts below, which stay only because they let a stuck read fail fast instead of
always waiting out the full HARD_TIMEOUT.

Run from the repository root:
    python scripts/own_composites.py 2018 2025              core70 blocks
    python scripts/own_composites.py 2018 --blocks ID,ID     only these blocks, for a quick test
    python scripts/own_composites.py 2018 2025 --parallel 4  up to 4 blocks built at once
Existing files are not rebuilt, so an interrupted run goes on where it stopped.
"""
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import planetary_computer
import rasterio
import requests
from pystac_client import Client
from rasterio.enums import Resampling

from esa_composites import write
from mangrove import paths
from mangrove.dataset import BANDS, NODATA, SCALES, input_blocks
from mangrove.download import s2_items
from mangrove.grid import BLOCK, read_on_block

# planetary_computer fetches its SAS tokens through a plain requests.Session.get() with no
# timeout (confirmed in its source, planetary_computer/sas.py) -- unlike our own STAC/GDAL calls,
# a stalled connection there (e.g. after the laptop sleeps and wakes) hangs forever instead of
# retrying. A default timeout, applied process-wide, closes that gap without touching the package.
_orig_request = requests.Session.request


def _request_with_timeout(self, method, url, **kwargs):
    kwargs.setdefault("timeout", 60)
    return _orig_request(self, method, url, **kwargs)


requests.Session.request = _request_with_timeout

PLANETARY_COMPUTER = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_BANDS = ("blue", "green", "red", "nir", "swir16", "swir22")
SCL_KEEP = (4, 5, 6)  # vegetation, bare soil, water (same convention as scripts/calibrar_compuestos.py)
GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5",
            "GDAL_HTTP_RETRY_DELAY": "2", "CPL_VSIL_CURL_CACHE_SIZE": str(64 << 20),
            "GDAL_HTTP_TIMEOUT": "30", "GDAL_HTTP_CONNECTTIMEOUT": "15"}
WORKERS = 4  # network threads per block. Lowered from 8: a flaky link (e.g. a VPN) piles up
# stalled connections faster with more of them open at once, and we saw 18 held open by one
# block alone -- well past what 8 workers across sequential s1_bands()/s2_bands() calls explains.
HARD_TIMEOUT = 900  # seconds a block-year subprocess gets before it's killed and retried later.
# Lowered from 1800: on a bad link almost every block was eating the full budget before failing,
# so halving it halves the time wasted per bad block without cutting into most healthy ones
# (measured block times under good conditions: 2-26 min; rare legitimately heavy ones up to ~35).
# scripts/calibrar_compuestos.py: own ≈ a * ESA + b (dB), fitted over block 17QME_r04_c03, 2020.
# Inverted here to bring our own composites onto ESA's scale: ESA_equiv = (own - b) / a.
VV_VH_FIT = {"vv": (0.91, -0.84), "vh": (0.68, -4.15)}


def to_esa_scale(band, db):
    a, b = VV_VH_FIT[band]
    return (db - b) / a


def read_band(href, block, resampling=Resampling.bilinear):
    """read_on_block(), or None if the read fails (skipped, not fatal: see module docstring)."""
    try:
        with rasterio.Env(**GDAL_ENV):
            return read_on_block(href, block, resampling)
    except rasterio.errors.RasterioIOError:
        return None


def s1_bands(block, year):
    """Median gamma0 VV and VH (dB, corrected to ESA's scale) of sentinel-1-rtc over the year."""
    stac = Client.open(PLANETARY_COMPUTER, modifier=planetary_computer.sign_inplace, timeout=60)
    items = list(stac.search(collections=["sentinel-1-rtc"], bbox=block.lonlat_bounds(),
                             datetime=f"{year}-01-01/{year}-12-31").items())
    stacks = {"vv": [], "vh": []}
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(read_band, it.assets[band].href, block): band
                   for it in items for band in stacks}
        for fut in as_completed(futures):
            arr = fut.result()
            if arr is not None:
                # float32: plenty of precision for a dB value rounded to SCALES later, and half the
                # memory of float64 -- this function can hold dozens of these stacked at once.
                arr = arr.astype("float32")
                arr[arr <= 0] = np.nan
                stacks[futures[fut]].append(arr)
    out = {}
    for band, stack in stacks.items():
        linear = np.nanmedian(np.stack(stack), axis=0) if stack else np.full((BLOCK, BLOCK), np.nan)
        out[band] = to_esa_scale(band, 10 * np.log10(linear))
    return out, len(items)


def s2_bands(block, year):
    """Median reflectance (blue..swir22) and NDVI percentiles (p90, p50, p10) of Earth Search
    sentinel-2-c1-l2a scenes over the year, masked to SCL in SCL_KEEP."""
    items = s2_items(bbox=block.lonlat_bounds(), datetime=f"{year}-01-01/{year}-12-31",
                      query={"grid:code": {"eq": f"MGRS-{block.tile}"}})
    needed = S2_BANDS + ("scl",)
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(read_band, it.assets[band].href, block,
                               Resampling.nearest if band == "scl" else Resampling.bilinear): (i, band)
                   for i, it in enumerate(items) for band in needed}
        read = {futures[fut]: fut.result() for fut in as_completed(futures)}

    stacks = {b: [] for b in S2_BANDS}
    ndvis = []
    for i, it in enumerate(items):
        if any(read.get((i, band)) is None for band in needed):
            continue
        ok = np.isin(read[i, "scl"], SCL_KEEP)
        refl = {}
        for band in S2_BANDS:
            info = it.assets[band].extra_fields["raster:bands"][0]
            dn = read[i, band]
            # float32, same reasoning as s1_bands: this dict ends up holding every scene of every
            # band for the whole year before the medians below collapse it.
            r = dn.astype("float32") * np.float32(info["scale"]) + np.float32(info["offset"])
            r[(dn == 0) | ~ok] = np.nan
            refl[band] = r
            stacks[band].append(r)
        ndvis.append((refl["nir"] - refl["red"]) / (refl["nir"] + refl["red"]))
    del read  # the raw per-scene reads: no longer needed, and nanmedian below needs its own room

    out = {band: np.nanmedian(np.stack(v), axis=0) if v else np.full((BLOCK, BLOCK), np.nan)
           for band, v in stacks.items()}
    p90, p50, p10 = (np.nanpercentile(np.stack(ndvis), [90, 50, 10], axis=0) if ndvis
                     else (np.full((BLOCK, BLOCK), np.nan),) * 3)
    out.update(ndvi_p90=p90, ndvi_p50=p50, ndvi_p10=p10)
    return out, len(items)


def composite(block, year):
    s1, n_s1 = s1_bands(block, year)
    s2, n_s2 = s2_bands(block, year)
    out = np.full((len(BANDS), BLOCK, BLOCK), NODATA, "int16")
    for name, arr in {**s2, **s1}.items():
        b = BANDS.index(name)
        valid = np.isfinite(arr)
        out[b][valid] = np.clip(np.round(arr[valid] / SCALES[b]), -32767, 32767)
    # vh_vv: a ratio in dB is the difference of the two dB bands, where both have data
    both = (out[BANDS.index("vv")] != NODATA) & (out[BANDS.index("vh")] != NODATA)
    b = BANDS.index("vh_vv")
    out[b][both] = np.clip(np.round((s1["vh"][both] - s1["vv"][both]) / SCALES[b]), -32767, 32767)
    write(paths.composite_path(f"own_{year}", block.id), out, block)
    return n_s1, n_s2


def run_one(block_id, year):
    """Build a single block-year and print its result line. Run as its own subprocess (see
    module docstring) so main() can bound it with a hard, OS-enforced timeout."""
    block = next(r["block"] for r in input_blocks() if r["block"].id == block_id)
    n_s1, n_s2 = composite(block, year)
    print(f"  [{year}] {block.id}: {n_s1} escenas S1, {n_s2} escenas S2", flush=True)


def run_with_hard_timeout(cmd, timeout):
    """Like subprocess.run(cmd, timeout=timeout), but the deadline is wall-clock (time.time()),
    not time.monotonic(): on macOS monotonic time pauses while the laptop sleeps, so a child that
    outlives a sleep/wake cycle can run for hours of real time while "seeing" far less than
    `timeout` elapse -- confirmed to be why both subprocess.run's own timeout and an earlier,
    monotonic-based version of this same loop let a child survive orphaned for over an hour.
    Returns the exit code, or None if it had to be killed for running past timeout."""
    proc = subprocess.Popen(cmd)
    deadline = time.time() + timeout
    while proc.poll() is None:
        if time.time() >= deadline:
            proc.kill()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass  # nothing more we can do; avoid hanging the orchestrator over it
            return None
        time.sleep(5)
    return proc.returncode


def build_one(block, year, total, done, lock, t0):
    """Build one block-year in its own subprocess and print its outcome. done is a 1-item list
    used as a shared, lock-protected counter across threads when --parallel > 1."""
    start = time.time()
    retcode = run_with_hard_timeout(
        [sys.executable, __file__, "--one", block.id, str(year)], HARD_TIMEOUT)
    if retcode is None:
        print(f"  [{year}] {block.id}: FALLÓ, pasó de {HARD_TIMEOUT}s (se reintenta en la "
              "próxima corrida)", flush=True)
        return
    if retcode != 0:
        print(f"  [{year}] {block.id}: FALLÓ (código {retcode}), se reintenta en la "
              "próxima corrida", flush=True)
        return
    with lock:
        done[0] += 1
        print(f"  ({done[0]}/{total}, {(time.time() - t0) / 60:.0f} min transcurridos, "
              f"{time.time() - start:.0f} s este bloque)", flush=True)


def main():
    args = sys.argv[1:]
    # values that belong to a flag (e.g. the 4 in --parallel 4) aren't years, even if they're
    # digit-only too: track their positions so the year scan below skips them.
    flag_values = {i + 1 for i, a in enumerate(args) if a in ("--blocks", "--parallel", "--one")}
    flag_values |= {i + 2 for i, a in enumerate(args) if a == "--one"}  # --one ID YEAR: both are flag values
    years = [int(a) for i, a in enumerate(args) if i not in flag_values and a.lstrip("-").isdigit()]
    blocks = [r["block"] for r in input_blocks()]
    if "--blocks" in args:
        wanted = set(args[args.index("--blocks") + 1].split(","))
        blocks = [b for b in blocks if b.id in wanted]
    parallel = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1

    if "--one" in args:
        i = args.index("--one")
        run_one(args[i + 1], int(args[i + 2]))
        return

    todo = [(block, year) for year in years for block in blocks
            if not paths.composite_path(f"own_{year}", block.id).exists()]
    total = len(blocks) * len(years)
    print(f"Own composites of {len(blocks)} blocks x {years} ({total - len(todo)}/{total} already done, "
          f"--parallel {parallel})", flush=True)
    done, t0, lock = [total - len(todo)], time.time(), threading.Lock()
    with ThreadPoolExecutor(parallel) as pool:
        futures = []
        for block, year in todo:
            if paths.composite_path(f"own_{year}", block.id).exists():
                continue  # built by another run (e.g. a watchdog restart) meanwhile
            futures.append(pool.submit(build_one, block, year, total, done, lock, t0))
        for fut in as_completed(futures):
            fut.result()  # surface any bug in build_one itself, instead of swallowing it
    print("Done")


if __name__ == "__main__":
    main()
