# Ficha del dataset

Datos para entrenar y evaluar la detección de manglar en Cuba en 2020: las 12 bandas de los compuestos anuales de
ESA WorldCover sobre los 705 bloques de las etiquetas, la etiqueta de tres mapas de [labels.md](labels.md) y un
catálogo de 11.224 parches de 256 × 256 píxeles repartidos en regiones de entrenamiento, validación y prueba.

## Motivación y uso previsto

La etapa de detección necesita, para cada píxel de 10 m de la costa cubana, las mismas entradas y una etiqueta
fiable. 2020 es el único año con tres mapas globales de manglar a 10 m (GMW, WorldCover y HGMF), y ESA publicó los
compuestos de Sentinel-2 y Sentinel-1 con que hizo WorldCover 2020, ya calculados para toda Cuba. Por eso el dataset
es de 2020.

Sirve para:

- entrenar y comparar modelos de segmentación (Random Forest por píxel, U-Net por parche) con las regiones de
  `blocks.csv`;
- estimar con esos modelos el área de manglar de 2020 por zona o provincia.

No sirve, sin más trabajo, para:

- medir la exactitud real de un modelo: la etiqueta sale de mapas, con sus propios errores. Hace falta una muestra
  anotada a mano, que es otra tarea;
- aplicar un modelo a otros años.

Las dos cosas se explican en [Limitaciones conocidas](#limitaciones-conocidas).

## Fuentes y licencias

| Datos | Para qué | Licencia |
|---|---|---|
| [ESA WorldCover 2020 v100](https://esa-worldcover.org): compuestos anuales de Sentinel-2 L2A y Sentinel-1 | Las 12 bandas de entrada | CC BY 4.0 |
| GMW v4.0.19, ESA WorldCover 2020 (clase 95) y HGMF 2020 | La etiqueta de 2020 | CC BY 4.0, CC BY 4.0 y CC0 |
| GMW v4.1.12 | Capas de 2018, 2020 y 2025 para la etapa de evolución | CC BY 4.0 |
| geoBoundaries CUB ADM0 y ADM1 | Contorno de Cuba y de sus provincias | ODbL 1.0 |

Los enlaces de las etiquetas están en [labels.md](labels.md). Todo se descarga gratis y sin cuenta. Quien publique
resultados hechos con las entradas debe citar: «© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel
data (2020) processed by ESA WorldCover consortium».

`data/raw_manifest.csv` guarda el tamaño y el SHA-256 de los 189 ficheros descargados (20,8 GB), y
`python scripts/manifest.py --check` comprueba que los de cada uno son esos mismos.

## Área

Los 705 bloques de `data/processed/blocks.csv`: cuadrados de 10,24 km de lado (1024 × 1024 píxeles de 10 m) en la
cuadrícula UTM de los tiles de Sentinel-2 que tienen algún píxel de manglar en Cuba según alguno de los tres mapas.
Suman 73.925 km², de los que cuentan 70.739: los bloques de tiles vecinos se solapan y cada lugar cuenta en uno
solo. Cómo se eligieron: [labels.md](labels.md).

## Etiqueta

`labels/2020/<bloque>.tif`: 1 manglar (GMW y al menos otro mapa), 0 no manglar (ningún mapa) y 255 ignorar (los
mapas discrepan, o el píxel no cuenta en el bloque). Son 390.994 ha de manglar. Al leer un bloque o un parche,
`mangrove.dataset.read()` marca además con 255 los píxeles a los que les falta alguna entrada: el 0,003 % del
manglar. Reglas y concordancia entre mapas: [labels.md](labels.md).

## Entradas

`data/processed/composites/esa_2020/<bloque>.tif`, sobre la misma cuadrícula que las etiquetas. Los compuestos
cubren todo 2020, del 1 de enero al 31 de diciembre, igual que la etiqueta.

| Bandas | Qué son | Producto de ESA |
|---|---|---|
| `blue`, `green`, `red`, `nir` | Reflectancia de superficie de Sentinel-2 L2A (B02, B03, B04 y B08), mediana del año | S2RGBNIR, 10 m |
| `swir16`, `swir22` | Reflectancia de B11 y B12, mediana del año | SWIR, 20 m |
| `ndvi_p90`, `ndvi_p50`, `ndvi_p10` | NDVI: percentiles 90, 50 y 10 del año | NDVI, 10 m |
| `vv`, `vh`, `vh_vv` | Retrodispersión gamma0 de Sentinel-1 en VV y en VH, mediana del año, y su cociente VH/VV, en dB | S1VVVHratio, 10 m |

- **Codificación**: int16. Valor físico = valor guardado × escala, que es 0,0001 en las nueve primeras bandas y 0,01
  en las de radar. La escala y el nombre de cada banda van en los metadatos del GeoTIFF. −32768 = sin dato.
- **Remuestreo**: ESA da los compuestos en latitud-longitud (1/12000°, y 1/6000° el SWIR). Se llevan a los 10 m en
  UTM de cada bloque con interpolación bilineal, banda por banda. Cada banda tiene sus propios huecos (`vh_vv`
  bastantes más que `vv` y `vh`), y remuestrear varias a la vez interpolaría a través de los huecos de una donde las
  otras tienen datos.
- **Sin dato**: el 0,2 % de los píxeles que cuentan, casi todo agua, y el 0,003 % del manglar.
- **Tamaño**: ~12 MB por bloque, 8,5 GB en total. Van comprimidos con deflate y en teselas de 256 × 256, una por
  parche.

`mangrove.dataset.read(bloque)` devuelve las entradas en unidades físicas (float32, NaN donde no hay dato) y la
etiqueta.

## Normalización

Media y desviación típica de cada banda sobre los 454.624.298 píxeles utilizables de los bloques de entrenamiento,
en unidades físicas (`reports/tables/band_stats.csv`). Para normalizar: `(x − media) / desviación`. Después, los NaN
pueden ponerse a 0, porque esos píxeles ya tienen etiqueta 255.

| Banda | Media | Desviación |
|---|---|---|
| `blue` | 0,0644 | 0,0391 |
| `green` | 0,0760 | 0,0415 |
| `red` | 0,0477 | 0,0306 |
| `nir` | 0,1330 | 0,1352 |
| `swir16` | 0,0926 | 0,0946 |
| `swir22` | 0,0543 | 0,0518 |
| `ndvi_p90` | 0,2715 | 0,4339 |
| `ndvi_p50` | 0,1598 | 0,4562 |
| `ndvi_p10` | −0,0680 | 0,5110 |
| `vv` | −13,7507 | 5,1301 |
| `vh` | −23,7492 | 8,4448 |
| `vh_vv` | −10,0665 | 3,8405 |

## Parches

Cada bloque se corta en 16 parches de 256 × 256 píxeles (2,56 km de lado). `data/processed/patches/patches.csv`
tiene uno por fila, con estas columnas:

- `patch_id`;
- el bloque y la posición de su esquina superior izquierda en él (`row`, `col`);
- la región, la zona y `core70`;
- el tipo;
- la fracción del parche que es utilizable, manglar, ignorada, de algún mapa, agua, tierra o confusable.

No se copian píxeles: `mangrove.dataset.read_patch(fila)` lee el parche del compuesto y de la etiqueta.

```python
import csv

from mangrove import paths
from mangrove.dataset import read_patch

with open(paths.PATCHES / "patches.csv", encoding="utf-8") as f:
    train = [p for p in csv.DictReader(f) if p["split"] == "train"]
x, y = read_patch(train[0])  # x: 12 × 256 × 256, float32, NaN sin dato; y: 0, 1 o 255 (ignorar)
```

El tipo se decide con los píxeles utilizables (los que cuentan en el bloque y tienen todas sus entradas), como
fracción del parche:

| Tipo | Regla |
|---|---|
| `mangrove` | Etiqueta 1 en al menos el 1 % |
| `doubtful` | Algún mapa ve manglar en al menos el 1 %, pero la etiqueta 1 cubre menos del 1 % |
| `hard_negative` | Ningún mapa ve manglar, y al menos el 20 % es bosque, cultivo o humedal herbáceo (clases 10, 40 y 90 de WorldCover): lo que un modelo puede confundir con manglar |
| `coast_negative` | Ningún mapa ve manglar; al menos el 10 % es agua y el 10 %, tierra |
| `other` | El resto. El 82 % de estos parches es agua abierta |

Se dejan fuera los 56 parches sin ningún píxel utilizable.

| Región | Bloques | Parches | `mangrove` | `doubtful` | `hard_negative` | `coast_negative` | `other` | Manglar (ha) |
|---|---|---|---|---|---|---|---|---|
| `train` | 455 | 7.237 | 2.014 | 321 | 1.519 | 60 | 3.323 | 245.374 |
| `val` | 123 | 1.957 | 555 | 113 | 408 | 21 | 860 | 55.719 |
| `test` | 93 | 1.488 | 494 | 35 | 326 | 1 | 632 | 74.811 |
| `buffer` | 34 | 542 | 156 | 26 | 85 | 9 | 266 | 15.077 |
| Total | 705 | 11.224 | 3.219 | 495 | 2.338 | 91 | 5.081 | 390.981 |

Los tipos sirven para equilibrar el muestreo al entrenar: por ejemplo, todos los `mangrove`, `hard_negative` y
`coast_negative`, y una parte de los `other`. En los `doubtful`, lo que algún mapa ve como manglar se ignora (255) y
el resto del parche es no manglar.

## Regiones

Las regiones vienen de `blocks.csv` ([labels.md](labels.md)). Hay 15 zonas costeras: tres son de prueba, dos de
validación y diez de entrenamiento. Los bloques de prueba o validación que tocan uno de entrenamiento pasan a
`buffer` y no se usan, para que un modelo no se evalúe en el mismo paisaje que vio al entrenar. Así, entre el centro
de un bloque de `val` o `test` y el de uno de `train` hay al menos 17,9 km. Cada parche está en la región de su bloque.

## Control de calidad

`scripts/dataset_qa.py` comprueba lo siguiente y termina con error si algo falla:

- que cada bloque tiene su compuesto y las cinco capas de etiquetas, todos en la misma cuadrícula;
- que la etiqueta de 2020 sigue a los votos píxel a píxel, y que las capas de GMW v4.1 cuentan los mismos píxeles;
- que como mucho el 0,1 % del manglar no tiene entradas (es el 0,003 %);
- que cada banda está dentro de lo que ESA puede codificar: un valor fuera indicaría un hueco leído como dato;
- que el manglar de las etiquetas suma lo mismo que en `labels_summary.csv` (390.994 ha), y que los parches tienen
  todo el que tiene entradas (390.981 ha);
- que cada parche está en la región de su bloque y que ningún bloque de `val` o `test` toca uno de `train`;
- que hay parches de manglar en `train`, `val` y `test`.

El resultado está en `reports/tables/dataset_qa.csv`. Con los datos actuales, pasan todas.

## Limitaciones conocidas

- **Solo 2020.** ESA publicó compuestos de 2020 y 2021, pero no de otros años. Para aplicar un modelo a 2018 o 2025
  (etapa de evolución) hacen falta compuestos propios: Sentinel-2 de Earth Search y Sentinel-1 de otra fuente, con
  otra máscara de nubes y otro periodo. Eso es un cambio de dominio. Antes de comparar años conviene validar el
  modelo también con compuestos propios de 2020.
- **Entradas y etiquetas no son independientes.** WorldCover 2020 se clasificó con estos mismos compuestos, y GMW v4
  y HGMF también se hicieron con imágenes de Sentinel-2 de 2020. Un modelo puede aprender a reproducir esos mapas,
  errores incluidos, y medirlo contra ellos sobrestima su acierto.
- **Lo que se ignora no se aprende.** El 28 % del manglar de algún mapa (bordes, manglar mixto, buena parte de la
  Ciénaga de Zapata) tiene etiqueta 255. El modelo no ve esos píxeles al entrenar, y su acierto en ellos no se mide.
- **Yana y bosque de ciénaga.** El equipo aún no ha decidido si la yana (*Conocarpus erectus*) y el bosque mixto de
  ciénaga cuentan como manglar. Los mapas no los tratan igual, y buena parte de ellos está en la zona ignorada.
- **Resolución.** A 10 m (20 m en SWIR) hay píxeles mezclados en los bordes, y el remuestreo bilineal suaviza las
  entradas.
- **Regiones fijas.** Las zonas de prueba y validación son paisajes concretos. Acertar en ellas no garantiza acertar
  en otras costas, ni fuera de Cuba.

## Cómo reproducirlo

Desde la raíz del repositorio, con el entorno de [labels.md](labels.md):

```
python scripts/labels.py            # bloques y etiquetas
python scripts/esa_composites.py    # descarga 17,4 GB y escribe 8,5 GB (6 min con 8 procesos)
python scripts/patches.py           # catálogo de parches y estadísticas de las bandas (20 s)
python scripts/dataset_qa.py        # control de calidad (20 s)
python scripts/manifest.py --check  # las descargas son las mismas que aquí
```

En total ocupa ~29 GB: 3,2 de las etiquetas, 17,4 de los compuestos de ESA y 8,5 de los bloques. Los dos primeros
pasos continúan donde iban si se interrumpen. `notebooks/03_dataset.ipynb` muestra los recuentos, el control de
calidad y un parche de cada tipo.
