"""Figuras del informe del MVP (prueba en Zapata). Se corre desde la raíz del repo con el .venv,
después de ejecutar notebooks/01_prueba_dataset_zapata.ipynb (usa data/interim)."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "figs"
OUT.mkdir(exist_ok=True)
INTERIM, RAW = ROOT / "data" / "interim", ROOT / "data" / "raw"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150,
                     "savefig.bbox": "tight"})
MANGLAR, TIERRA, AGUA, NARANJA = "#1f7a4d", "#b08d57", "#2a7ab9", "#e08a1e"

BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]
with rasterio.open(INTERIM / "zapata_s2_seca_2019-20.tif") as src:
    PROFILE = src.profile
    c = {}
    for i, b in enumerate(BANDS, start=1):
        a = src.read(i).astype("float32")
        a[a == 0] = np.nan
        c[b] = a / 10000
with rasterio.open(INTERIM / "zapata_gmw_2020.tif") as src:
    gmw = src.read(1)
H, W = gmw.shape


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


ndvi = ratio(c["nir"] - c["red"], c["nir"] + c["red"])
mndwi = ratio(c["green"] - c["swir16"], c["green"] + c["swir16"])
mvi = np.clip(ratio(c["nir"] - c["green"], c["swir16"] - c["green"]), -10, 50)


def stretch(img, lo=2, hi=98):
    a, b = np.nanpercentile(img, [lo, hi])
    return np.nan_to_num(np.clip((img - a) / (b - a), 0, 1))


GLOBAL = {b: np.nanpercentile(c[b], [2, 98]) for b in BANDS}


def rgb(sl, bands=("red", "green", "blue"), local=True):
    if local:
        return stretch(np.dstack([c[b][sl] for b in bands]))
    return np.dstack([np.nan_to_num(np.clip((c[b][sl] - GLOBAL[b][0]) / (GLOBAL[b][1] - GLOBAL[b][0]), 0, 1))
                      for b in bands])


# Ventana de ejemplo (5 x 5 km) en la costa, la misma para varias figuras
edge = (gmw != np.roll(gmw, 1, axis=0)) | (gmw != np.roll(gmw, 1, axis=1))
B = 500
blocks = edge[: H // B * B, : W // B * B].reshape(H // B, B, W // B, B).sum(axis=(1, 3))
r, q = np.unravel_index(np.argmax(blocks), blocks.shape)
Z = np.s_[r * B:(r + 1) * B, q * B:(q + 1) * B]

# 1. Lo que ve el satélite: bandas del mismo lugar ------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
ax[0].imshow(rgb(Z))
ax[0].set_title("Color natural (rojo, verde, azul)")
ax[1].imshow(stretch(c["nir"][Z]), cmap="gray")
ax[1].set_title("Infrarrojo cercano (NIR)")
ax[2].imshow(rgb(Z, ("swir16", "nir", "red")))
ax[2].set_title("Falso color (SWIR 1, NIR, rojo)")
for a in ax:
    a.axis("off")
plt.savefig(OUT / "01_bandas.png")
plt.close()

# 2. Firma espectral ------------------------------------------------------------------------------
labels = ["Azul", "Verde", "Rojo", "Infrarrojo\ncercano (NIR)", "SWIR 1", "SWIR 2"]
classes = {
    "Manglar (según GMW)": (gmw == 1, MANGLAR),
    "Otra vegetación de tierra": ((gmw == 0) & (ndvi > 0.6) & (mndwi < 0), TIERRA),
    "Agua": (mndwi > 0.3, AGUA),
}
fig, ax = plt.subplots(figsize=(8.5, 4.4))
x = np.arange(len(BANDS))
for name, (m, col) in classes.items():
    ax.plot(x, [np.nanmedian(c[b][m]) for b in BANDS], "-o", color=col, lw=2.5, label=name)
ax.set_xticks(x, labels)
ax.set_ylabel("Reflectancia (fracción de luz que rebota)")
ax.axvspan(2.6, 3.4, color="#eee", zorder=0)
ax.axvspan(3.6, 5.4, color="#f6f1e6", zorder=0)
ax.text(3, 0.005, "alta reflectancia\nde la vegetación", ha="center", fontsize=9, color="#555")
ax.text(4.5, 0.17, "menor reflectancia SWIR\ndel manglar", ha="center", fontsize=9, color="#555")
ax.legend(frameon=False, loc="upper left")
ax.set_title("Firma espectral por clase (mediana de la zona de prueba)")
plt.savefig(OUT / "02_firma_espectral.png")
plt.close()

# 3. Nubes: una escena nublada, su máscara SCL y el compuesto --------------------------------------
with rasterio.open(INTERIM / "zapata_gmw_2020.tif") as src:
    tr = src.transform
bbox_utm = (tr.c + Z[1].start * 10, tr.f - Z[0].stop * 10, tr.c + Z[1].stop * 10, tr.f - Z[0].start * 10)
zt = rasterio.transform.from_origin(bbox_utm[0], bbox_utm[3], 10, 10)


def read_zoom(href, resampling):
    with rasterio.open(href) as s, WarpedVRT(s, crs=PROFILE["crs"], transform=zt, width=B, height=B,
                                             resampling=resampling) as v:
        return v.read(1).astype("float32")


stac = Client.open("https://earth-search.aws.element84.com/v1")
cand = list(stac.search(collections=["sentinel-2-c1-l2a"], bbox=[-81.85, 22.10, -81.35, 22.40],
                        datetime="2019-11-01/2020-04-30",
                        query={"eo:cloud_cover": {"gt": 20, "lt": 60}, "grid:code": {"eq": "MGRS-17QME"}}).items())
best = None
for it in sorted(cand, key=lambda i: i.properties["eo:cloud_cover"]):
    scl = read_zoom(it.assets["scl"].href, Resampling.nearest)
    frac = np.isin(scl, [3, 8, 9, 10]).mean()
    if 0.2 < frac < 0.7:
        best = (it, scl, frac)
        break
if best is None:
    sys.exit("No encontré una escena con nubes parciales en la ventana")
it, scl, frac = best
one = stretch(np.dstack([read_zoom(it.assets[b].href, Resampling.nearest) for b in ("red", "green", "blue")]))
cloud = np.isin(scl, [3, 8, 9, 10])
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
ax[0].imshow(one)
ax[0].set_title(f"Escena del {it.properties['datetime'][:10]}\n({frac:.0%} de la ventana con nubes o sombra)")
ax[1].imshow(one)
ax[1].imshow(np.ma.masked_where(~cloud, cloud), cmap=ListedColormap(["#e0245e"]), alpha=0.65)
ax[1].set_title("Máscara SCL\n(píxeles descartados en rosado)")
ax[2].imshow(rgb(Z))
ax[2].set_title("Compuesto de mediana\n(5 escenas)")
for a in ax:
    a.axis("off")
plt.savefig(OUT / "03_nubes_compuesto.png")
plt.close()

# 4. Índices -------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 4.9))
for a, (img, cmap, lim, t) in zip(ax, [
        (ndvi[Z], "RdYlGn", (-0.2, 0.9), "NDVI (vegetación)"),
        (mndwi[Z], "Blues", (-0.6, 0.6), "MNDWI (agua)"),
        (mvi[Z], "YlGn", (0, 12), "MVI (manglar)")]):
    im = a.imshow(img, cmap=cmap, vmin=lim[0], vmax=lim[1])
    a.set_title(t)
    a.axis("off")
    plt.colorbar(im, ax=a, fraction=0.046, pad=0.02)
plt.savefig(OUT / "04_indices.png")
plt.close()

# 5. MVI dentro y fuera de GMW --------------------------------------------------------------------
valid = np.isfinite(c["red"])
land = valid & (mndwi < 0)
fig, ax = plt.subplots(figsize=(8.5, 3.8))
bins = np.linspace(-2, 16, 90)
ax.hist(mvi[(gmw == 0) & land], bins=bins, density=True, color=TIERRA, alpha=0.7, label="Tierra no manglar")
ax.hist(mvi[(gmw == 1) & valid], bins=bins, density=True, color=MANGLAR, alpha=0.75, label="Manglar según GMW")
ax.set_xlabel("Valor del MVI")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.legend(frameon=False)
ax.set_title("Distribución del MVI dentro y fuera del manglar de GMW")
plt.savefig(OUT / "05_mvi_histograma.png")
plt.close()

# 6. Parches -------------------------------------------------------------------------------------
P = 256
fig, ax = plt.subplots(figsize=(12, 7.8))
ax.imshow(rgb(np.s_[:, :]))
overlay = np.zeros((H, W, 4))
n_m = 0
for i in range(0, H - P + 1, P):
    for j in range(0, W - P + 1, P):
        if gmw[i:i + P, j:j + P].mean() >= 0.01:
            n_m += 1
            overlay[i:i + P, j:j + P] = [1.0, 0.85, 0.1, 0.30]
            ax.add_patch(Rectangle((j, i), P, P, fill=False, edgecolor="#ffd60a", lw=1.6, zorder=3))
ax.imshow(overlay)
for i in range(0, H - P + 1, P):
    ax.axhline(i, color="white", lw=0.3, alpha=0.6)
for j in range(0, W - P + 1, P):
    ax.axvline(j, color="white", lw=0.3, alpha=0.6)
ax.set_title(f"Parches de 256 × 256 px: {n_m} de 260 contienen manglar (en amarillo)")
ax.axis("off")
plt.savefig(OUT / "06_parches_grilla.png")
plt.close()

fracs = []
for i in range(0, H - P + 1, P):
    for j in range(0, W - P + 1, P):
        f = gmw[i:i + P, j:j + P].mean()
        if 0.15 < f < 0.6:
            fracs.append((f, i, j))
picks = [fracs[k] for k in np.linspace(0, len(fracs) - 1, 3).astype(int)]
fig, ax = plt.subplots(2, 3, figsize=(11, 7.6))
for k, (f, i, j) in enumerate(picks):
    sl = np.s_[i:i + P, j:j + P]
    ax[0, k].imshow(rgb(sl))
    ax[0, k].set_title(f"Parche {k + 1}: imagen")
    ax[1, k].imshow(gmw[sl], cmap=ListedColormap(["#f3efe6", MANGLAR]), vmin=0, vmax=1)
    ax[1, k].set_title(f"Etiqueta GMW ({f:.0%} manglar)")
for a in ax.ravel():
    a.axis("off")
fig.suptitle("Ejemplos de pares imagen-etiqueta del conjunto de datos", y=1.0, fontsize=13)
plt.savefig(OUT / "07_parches_ejemplos.png")
plt.close()

# 7. Mapa de Cuba con GMW ------------------------------------------------------------------------
GMW_ZIP = "https://zenodo.org/records/12756047/files/gmw_mng_2020_v4019_gtiff.zip"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [offset, self.pos + offset, self.size + offset][whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req).read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


tiles = [f"GMW_N{lat}W{lon:03d}_v4019_mng.tif" for lat in range(20, 25) for lon in range(75, 86)]
(RAW / "gmw").mkdir(parents=True, exist_ok=True)
missing = [t for t in tiles if not (RAW / "gmw" / t).exists()]
if missing:
    with zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(GMW_ZIP), buffer_size=1 << 20)) as z:
        names = set(z.namelist())
        for t in missing:
            if t in names:
                (RAW / "gmw" / t).write_bytes(z.read(t))

F = 50  # 0,005 grados por celda (~500 m)
lon0, lat1 = -85, 24
grid = np.zeros((5 * 200, 11 * 200), dtype="float32")
total_ha = 0.0
for t in tiles:
    p = RAW / "gmw" / t
    if not p.exists():
        continue
    with rasterio.open(p) as s:
        a = s.read(1)
        b = s.bounds
    rows_lat = b.top - (np.arange(a.shape[0]) + 0.5) * 0.0001
    cols_lon = b.left + (np.arange(a.shape[1]) + 0.5) * 0.0001
    LAT, LON = rows_lat[:, None], cols_lon[None, :]
    keep = (LAT >= 19.75)  # fuera Islas Caimán (19,3 N)
    keep = keep & ~((LON > -76.5) & (LAT > 21.5))  # fuera Bahamas del sur (Ragged Island, Long Island)
    keep = keep & ~((LON > -81) & (LAT > 23.4))  # fuera Cay Sal (Bahamas)
    a = a * keep
    px_ha = (0.0001 * 111_320) * (0.0001 * 111_320 * np.cos(np.radians(rows_lat))) / 1e4
    total_ha += float((a.sum(axis=1) * px_ha).sum())
    frac = a.reshape(200, F, 200, F).mean(axis=(1, 3))
    r0, c0 = int(round((lat1 - b.top) / 0.005)), int(round((b.left - lon0) / 0.005))
    grid[r0:r0 + 200, c0:c0 + 200] = frac
(OUT / "cuba_gmw_ha.txt").write_text(f"{total_ha:.0f}\n")

fig, ax = plt.subplots(figsize=(13, 5.2))
ax.set_facecolor("#eef3f6")
shown = np.ma.masked_where(grid < 0.01, grid)
ax.imshow(shown, cmap="Greens", vmin=0, vmax=0.6, extent=[-85, -74, 19, 24], interpolation="nearest")
ax.add_patch(Rectangle((-81.85, 22.10), 0.5, 0.3, fill=False, edgecolor="#d62728", lw=2.2))
ax.annotate("Zona de prueba:\nCiénaga de Zapata", xy=(-81.6, 22.1), xytext=(-82.6, 20.6), color="#d62728",
            fontsize=11, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.6))
ax.set_xlim(-85, -74)
ax.set_ylim(19.6, 23.4)
ax.set_aspect(1 / np.cos(np.radians(21.5)))
ax.set_xlabel("Longitud")
ax.set_ylabel("Latitud")
ax.set_title(f"Manglar de Cuba según GMW 2020: ~{total_ha / 1000:,.0f} mil ha (celdas de ~500 m con manglar)")
plt.savefig(OUT / "08_cuba_gmw.png")
plt.close()
print("Cuba GMW 2020 (aprox.) ha:", round(total_ha))
