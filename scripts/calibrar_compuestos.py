"""Calibra la escala de los compuestos anuales de ESA WorldCover 2020 contra la escena Sentinel-2 L2A más despejada de la temporada seca 2019-20,
y valida una fuente independiente de Sentinel-1 (sentinel-1-rtc de Microsoft Planetary Computer) para armar
compuestos caseros de otros años (2018, 2025), para los que ESA no publicó compuesto.

Ventana de prueba en la costa de Zapata. La parte de Sentinel-2 compara píxel a píxel (en la grilla de 0,0001
grados) y ajusta una recta valor_compuesto = a * reflectancia + b por banda. El compuesto es mediana anual y la
escena es de un solo día, así que se espera dispersión; lo que interesa es la escala.

La parte de Sentinel-1 arma, sobre la grilla UTM de un bloque real (17QME_r04_c03, dentro de la ventana de
prueba y con compuesto ESA ya en disco), la mediana anual de VV y VH de sentinel-1-rtc y la compara contra el
VV/VH del compuesto oficial de ESA 2020. Si coinciden bien, es razonable esperar que la misma receta (misma
fuente, mismo cálculo) dé compuestos utilizables para 2018 y 2025, donde no hay con qué comparar directamente;
por eso también se construyen esos dos años, solo para revisar que los valores salgan en un rango sano.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import planetary_computer
import rasterio
import rasterio.warp
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

from mangrove.dataset import BANDS
from mangrove.dataset import read as read_block

W, S, E, N = -81.75, 22.20, -81.55, 22.32
RES = 0.0001
T = from_origin(W, N, RES, RES)
SHAPE = (int(round((N - S) / RES)), int(round((E - W) / RES)))
WC = "https://esa-worldcover-s{s}.s3.eu-central-1.amazonaws.com/{k}/2020/N22/ESA_WorldCover_10m_2020_v100_N22W082_{n}.tif"


def on_grid(href, band, resampling=Resampling.bilinear):
    with rasterio.open(href) as src, WarpedVRT(src, crs="EPSG:4326", transform=T, width=SHAPE[1], height=SHAPE[0],
                                               resampling=resampling) as vrt:
        return vrt.read(band).astype("float64")


stac = Client.open("https://earth-search.aws.element84.com/v1")
items = stac.search(collections=["sentinel-2-c1-l2a"], bbox=(W, S, E, N), datetime="2019-11-01/2020-04-30",
                    query={"grid:code": {"eq": "MGRS-17QME"}}).items()
item = min(items, key=lambda it: it.properties["eo:cloud_cover"])
print("Escena:", item.id)


def refl(name):
    a = item.assets[name]
    info = a.extra_fields["raster:bands"][0]
    dn = on_grid(a.href, 1)
    r = dn * info["scale"] + info["offset"]
    r[dn == 0] = np.nan
    return r


scl = on_grid(item.assets["scl"].href, 1, Resampling.nearest)
ok = np.isin(scl, [4, 5, 6])  # vegetación, suelo, agua
s2 = {k: refl(k) for k in ["blue", "green", "red", "nir", "swir16", "swir22"]}

u = lambda s, k, n: "/vsicurl/" + WC.format(s=s, k=k, n=n)
comp = {}
for i, k in enumerate(["blue", "green", "red", "nir"], start=1):
    comp[k] = on_grid(u(2, "rgbnir", "S2RGBNIR"), i)
for i, k in enumerate(["swir16", "swir22"], start=1):
    comp[k] = on_grid(u(2, "swir", "SWIR"), i)
ndvi_dn = {f"ndvi_{p}": on_grid(u(2, "ndvi", "NDVI"), i) for i, p in enumerate(["p90", "p50", "p10"], start=1)}

print("\nBanda    pendiente  intercepto   r    (compuesto_DN ≈ a * reflectancia + b)")
for k in s2:
    m = ok & np.isfinite(s2[k]) & (comp[k] > 0) & (comp[k] < 255 if k.startswith("swir") else True)
    a, b = np.polyfit(s2[k][m], comp[k][m], 1)
    r = np.corrcoef(s2[k][m], comp[k][m])[0, 1]
    print(f"{k:8s} {a:9.1f} {b:10.1f} {r:6.3f}   DN p5/p50/p95 {np.percentile(comp[k][m], [5, 50, 95]).round(0)}")

ndvi_s2 = (s2["nir"] - s2["red"]) / (s2["nir"] + s2["red"])
m = ok & np.isfinite(ndvi_s2) & (ndvi_dn["ndvi_p50"] < 255)
a, b = np.polyfit(ndvi_s2[m], ndvi_dn["ndvi_p50"][m], 1)
print(f"\nNDVI p50: DN ≈ {a:.1f} * NDVI + {b:.1f}  (r={np.corrcoef(ndvi_s2[m], ndvi_dn['ndvi_p50'][m])[0, 1]:.3f})")


# --- Sentinel-1: compuesto casero (Planetary Computer, sentinel-1-rtc) contra el oficial de ESA ---

BLOCK_ID = "17QME_r04_c03"  # core70, dentro de la ventana de prueba, compuesto ESA ya en data/processed
LEFT, TOP, EPSG, SIZE, RES_M = 430680, 2459060, 32617, 1024, 10

pc_stac = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
block_transform = from_origin(LEFT, TOP, RES_M, RES_M)
block_bbox_ll = rasterio.warp.transform_bounds(f"EPSG:{EPSG}", "EPSG:4326", LEFT, TOP - SIZE * RES_M, LEFT + SIZE * RES_M, TOP)
GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5",
            "GDAL_HTTP_RETRY_DELAY": "2", "CPL_VSIL_CURL_CACHE_SIZE": str(64 << 20)}


def read_band(href):
    """Una banda de una escena, reproyectada a la grilla del bloque, o None si la lectura falla."""
    try:
        with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src, WarpedVRT(
                src, crs=f"EPSG:{EPSG}", transform=block_transform, width=SIZE, height=SIZE,
                resampling=Resampling.bilinear) as vrt:
            arr = vrt.read(1).astype("float64")
        arr[arr <= 0] = np.nan
        return arr
    except rasterio.errors.RasterioIOError as e:
        print(f"  (lectura fallida, se omite: {e})")
        return None


def s1_composite(year):
    """Mediana anual de VV y VH (dB), de las escenas legibles de sentinel-1-rtc sobre la grilla del bloque."""
    items = list(pc_stac.search(collections=["sentinel-1-rtc"], bbox=block_bbox_ll,
                                datetime=f"{year}-01-01/{year}-12-31").items())
    stacks = {"vv": [], "vh": []}
    jobs = [(band, it.assets[band].href) for it in items for band in stacks]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(read_band, href): band for band, href in jobs}
        for fut in as_completed(futures):
            arr = fut.result()
            if arr is not None:
                stacks[futures[fut]].append(arr)
    linear = {band: np.nanmedian(np.stack(v), axis=0) for band, v in stacks.items()}
    db = {band: 10 * np.log10(v) for band, v in linear.items()}
    return db, len(items), {band: len(v) for band, v in stacks.items()}


esa_x, _ = read_block(BLOCK_ID)
esa_db = {band: esa_x[BANDS.index(band)] for band in ("vv", "vh")}

print(f"\nSentinel-1 ({BLOCK_ID}, sentinel-1-rtc vs. compuesto oficial de ESA 2020):")
for year in (2020, 2018, 2025):
    own_db, n_scenes, n_read = s1_composite(year)
    print(f"\n{year} ({n_scenes} escenas encontradas, {n_read} leídas):")
    for band in ("vv", "vh"):
        own = own_db[band]
        p5, p50, p95 = np.nanpercentile(own, [5, 50, 95])
        print(f"  {band}: dB p5/p50/p95 propio {p5:.1f}/{p50:.1f}/{p95:.1f}", end="")
        if year == 2020:
            ref = esa_db[band]
            m = np.isfinite(own) & np.isfinite(ref)
            bias = np.mean(own[m] - ref[m])
            rmse = np.sqrt(np.mean((own[m] - ref[m]) ** 2))
            r = np.corrcoef(own[m], ref[m])[0, 1]
            a, b = np.polyfit(ref[m], own[m], 1)
            print(f"  | vs. ESA: sesgo {bias:+.2f} dB, RMSE {rmse:.2f} dB, r={r:.3f}, propio ≈ {a:.2f}*ESA + {b:.2f}")
        else:
            print()
