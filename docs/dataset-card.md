# Ficha del dataset

Datos para entrenar y evaluar la detección de manglar en Cuba en 2020: las 12 bandas de los compuestos anuales de
ESA WorldCover sobre 233 de los 705 bloques de las etiquetas (los de `core70` y todos los de prueba), la etiqueta de
tres mapas de [labels.md](labels.md) y un catálogo de 3.725 parches de 256 × 256 píxeles repartidos en regiones de
entrenamiento, validación y prueba. Con `--all`, los mismos scripts lo hacen para los 705 bloques.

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

- medir la exactitud real de un modelo: la etiqueta sale de mapas, con sus propios errores. Para eso está la muestra
  anotada a mano de [validation.md](validation.md);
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

`data/raw_manifest.csv` guarda el tamaño y el SHA-256 de los 57 ficheros descargados (3,4 GB). Los compuestos de ESA
no se descargan enteros, sino que se leen por partes desde AWS ([Entradas](#entradas)). Por eso
`data/remote_manifest.csv` guarda el tamaño y el ETag de sus 132 ficheros (17,4 GB), que cambia si ESA sustituye
alguno. `python scripts/manifest.py --check` comprueba que los ficheros de cada uno, locales y remotos, son esos
mismos.

## Área

Los 705 bloques de `data/processed/blocks.csv`: cuadrados de 10,24 km de lado (1024 × 1024 píxeles de 10 m) en la
cuadrícula UTM de los tiles de Sentinel-2 que tienen algún píxel de manglar en Cuba según alguno de los tres mapas.
Suman 73.925 km², de los que cuentan 70.739: los bloques de tiles vecinos se solapan y cada lugar cuenta en uno
solo. Cómo se eligieron: [labels.md](labels.md).

Las etiquetas cubren los 705 bloques. Las entradas, por defecto, solo 233 (`mangrove.dataset.input_blocks`):

- los 175 de `core70`, que juntos tienen el 70 % del manglar de GMW. Son los bloques del equipo para los compuestos
  de las tres temporadas, y de ellos salen todos los de entrenamiento y validación;
- los 58 bloques de prueba que no están en `core70`. Tienen de media 221 ha de manglar, frente a 1.772 los de prueba
  de `core70`. Sin ellos, la prueba solo vería manglar denso y no diría cómo le va a un modelo con el disperso.

Los 233 bloques tienen 288.470 ha de manglar, el 74 % de la etiqueta. Sus entradas ocupan 2,8 GB y se leen 3,5 GB de
AWS, frente a 8,5 GB y 7,5 GB con los 705.

## Etiqueta

`labels/2020/<bloque>.tif`: 1 manglar (GMW y al menos otro mapa), 0 no manglar (ningún mapa) y 255 ignorar (los
mapas discrepan, o el píxel no cuenta en el bloque). Son 390.994 ha de manglar, 288.470 de ellas en los bloques con
entradas. Al leer un bloque o un parche, `mangrove.dataset.read()` marca además con 255 los píxeles a los que les
falta alguna entrada: el 0,003 % del manglar. Reglas y concordancia entre mapas: [labels.md](labels.md).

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
- **Lectura**: ESA guarda los compuestos en AWS en ficheros de 1° × 1° (cuatro productos por cuadrado), como GeoTIFF
  optimizados para la nube: cortados en teselas internas de 1024 × 1024 píxeles, de las que el servidor entrega solo
  las que se piden. GDAL lee las que caen bajo cada bloque, y un mismo proceso hace uno tras otro los bloques con
  centro en el mismo cuadrado de 1°, para que su caché sirva lo que comparten los vecinos. Así se leen 3,5 GB de los
  16,4 GB de los ficheros que tocan los 233 bloques, y nada queda en `data/raw`.
- **Tamaño**: ~12 MB por bloque, 2,8 GB los 233 bloques (8,5 GB los 705). Van comprimidos con deflate y en teselas de
  256 × 256, una por parche.

`mangrove.dataset.read(bloque)` devuelve las entradas en unidades físicas (float32, NaN donde no hay dato) y la
etiqueta.

## Normalización

Media y desviación típica de cada banda sobre los 111.221.906 píxeles utilizables de los bloques de entrenamiento,
en unidades físicas (`reports/tables/band_stats.csv`). Para normalizar: `(x − media) / desviación`. Después, los NaN
pueden ponerse a 0, porque esos píxeles ya tienen etiqueta 255.

| Banda | Media | Desviación |
|---|---|---|
| `blue` | 0,0531 | 0,0299 |
| `green` | 0,0701 | 0,0332 |
| `red` | 0,0455 | 0,0261 |
| `nir` | 0,1502 | 0,1299 |
| `swir16` | 0,0944 | 0,0884 |
| `swir22` | 0,0521 | 0,0474 |
| `ndvi_p90` | 0,3568 | 0,4515 |
| `ndvi_p50` | 0,2399 | 0,4877 |
| `ndvi_p10` | 0,0321 | 0,5435 |
| `vv` | −12,5248 | 5,0965 |
| `vh` | −21,2284 | 7,9540 |
| `vh_vv` | −8,7555 | 3,5327 |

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
| `other` | El resto. El 76 % de estos parches es agua abierta |

Se dejan fuera los 3 parches sin ningún píxel utilizable.

| Región | Bloques | Parches | `mangrove` | `doubtful` | `hard_negative` | `coast_negative` | `other` | Manglar (ha) |
|---|---|---|---|---|---|---|---|---|
| `train` | 111 | 1.773 | 988 | 72 | 255 | 1 | 457 | 175.588 |
| `val` | 22 | 352 | 186 | 18 | 60 | 0 | 88 | 28.183 |
| `test` | 93 | 1.488 | 494 | 35 | 326 | 1 | 632 | 74.811 |
| `buffer` | 7 | 112 | 77 | 4 | 7 | 0 | 24 | 9.880 |
| Total | 233 | 3.725 | 1.745 | 129 | 648 | 2 | 1.201 | 288.462 |

Los tipos sirven para equilibrar el muestreo al entrenar: por ejemplo, todos los `mangrove`, `hard_negative` y
`coast_negative`, y una parte de los `other`. En los `doubtful`, lo que algún mapa ve como manglar se ignora (255) y
el resto del parche es no manglar.

## Regiones

Las regiones vienen de `blocks.csv` ([labels.md](labels.md)). Hay 15 zonas costeras: tres son de prueba, dos de
validación y diez de entrenamiento. Los bloques de prueba o validación que tocan uno de entrenamiento pasan a
`buffer` y no se usan, para que un modelo no se evalúe en el mismo paisaje que vio al entrenar. Así, entre el centro
de un bloque de `val` o `test` y el de uno de `train` hay al menos 20,2 km (17,9 km con los 705 bloques). Cada parche
está en la región de su bloque. De los bloques con entradas, los de `train`, `val` y `buffer` son solo los de
`core70`, y los de `test` son todos.

## Control de calidad

`scripts/dataset_qa.py` comprueba lo siguiente y termina con error si algo falla:

- que cada bloque tiene su compuesto y las cinco capas de etiquetas, todos en la misma cuadrícula;
- que la etiqueta de 2020 sigue a los votos píxel a píxel, y que las capas de GMW v4.1 cuentan los mismos píxeles;
- que como mucho el 0,1 % del manglar no tiene entradas (es el 0,003 %);
- que cada banda está dentro de lo que ESA puede codificar: un valor fuera indicaría un hueco leído como dato;
- que el manglar de cada bloque suma lo mismo que en `blocks.csv` (288.470 ha en los 233 bloques), y que los parches
  tienen todo el que tiene entradas (288.462 ha);
- que cada parche está en la región de su bloque y que ningún bloque de `val` o `test` toca uno de `train`;
- que hay parches de manglar en `train`, `val` y `test`.

El resultado está en `reports/tables/dataset_qa.csv`. Con los datos actuales pasan todas, también con `--all`.

## Limitaciones conocidas

- **Solo 2020 (en parte resuelto).** ESA publicó compuestos de 2020 y 2021, pero no de otros años. Para 2018 y 2025
  (etapa de evolución) se construyen compuestos propios con otra fuente, ya validada contra la de ESA en 2020: ver
  [Entradas de 2018 y 2025](#entradas-de-2018-y-2025-etapa-de-evolución).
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
- **Lo que queda fuera de los 233 bloques.** Por defecto no hay entradas para el 26 % del manglar de la etiqueta, el
  más disperso, ni para casi toda la costa sin manglar: los parches `coast_negative` pasan de 91 con los 705 bloques
  a 2. Un modelo entrenado así ve poca costa sin manglar, y la prueba fuera de `core70` dirá cuánto le afecta. En esos
  bloques está además el 35 % del cambio bruto de manglar entre 2018 y 2025 según GMW v4.1 (capas `gmw_2018` y
  `gmw_2025`). `--all` genera las entradas de los 705.

## Entradas de 2018 y 2025 (etapa de evolución)

ESA solo publicó compuestos anuales para 2020 y 2021. Para aplicar el modelo a otros años hace falta construir
compuestos propios con la misma receta (mediana anual, las mismas bandas), a partir de una fuente que cubra 2018,
2020 y 2025 por igual, y validarla contra el compuesto oficial en el único año en que se puede comparar: 2020.

**Fuentes elegidas:**

- **Sentinel-2**: Earth Search (`sentinel-2-c1-l2a`, Element 84/AWS), que reprocesó todo el archivo con un único
  algoritmo (Colección 1), evitando el salto de calibración que ESA introdujo en enero de 2022.
- **Sentinel-1**: `sentinel-1-rtc` de Microsoft Planetary Computer (procesado por Catalyst; gamma0 con corrección
  de terreno, calibrado según la misma norma que usa ESA, ESA-EOPG-CSCOP-TN-0002). Descartada: Digital Earth Africa
  Sentinel-1 RTC, que solo cubre África.

**Validación** (bloque `17QME_r04_c03`, sur de Zapata, `scripts/calibrar_compuestos.py`): la mediana anual de VV y
VH de `sentinel-1-rtc` en 2020, comparada píxel a píxel contra el VV/VH del compuesto oficial de ESA:

| Banda | r | Sesgo | RMSE | Ajuste (propio ≈ a·ESA + b) |
|---|---|---|---|---|
| VV | 0,994 | +0,31 dB | 0,89 dB | a = 0,91, b = −0,84 |
| VH | 0,992 | +2,13 dB | 3,35 dB | a = 0,68, b = −4,15 |

VV coincide casi 1:1 con ESA. VH tiene buena correlación pero sale comprimido: distintos procesadores calibran la
polarización cruzada de forma algo distinta (menos señal que en copolar). Antes de usar VH de 2018 o 2025 hay que
corregirlo con la recta de arriba, para dejarlo en la escala con la que se entrenó el modelo. Para 2018 y 2025, la
mediana anual de ambas bandas sale en un rango muy parecido al de 2020 (VV p50 entre −8,7 y −9,1 dB; VH p50 entre
−13,9 y −14,3 dB): no hay señal de que la fuente cambie de comportamiento entre años.

Sentinel-2 (una escena de la temporada seca 2019-2020) también coincide bien con el compuesto de ESA, con
pendiente e intercepto propios de cada banda (ver el script); falta repetir esa comparación con una escena de
2018 y de 2025.

**Construcción de los compuestos (en curso).** `scripts/own_composites.py` aplica la receta ya validada arriba a
los 233 bloques, para 2018 y 2025 (466 archivos en total). Se intentó correrlo en la laptop del equipo: tras 4 días
corriendo, con reinicios automáticos ante caídas de red, solo llegó a ~10 % (49/466) — el cuello de botella no fue
cómputo sino la red residencial (incluida una VPN que dejaba conexiones a Planetary Computer/Earth Search a medias
en vez de fallarlas rápido). El plan es correr el mismo script, sin cambios, en un VPS con salida a internet estable
y cercana a esas dos fuentes (AWS/Azure), y traer de vuelta solo los compuestos terminados (~17 MB cada uno, ~7,7 GB
en total) en vez de las escenas crudas.

**Pendiente:** construir los compuestos completos (no solo la ventana de prueba) de 2018 y 2025 con esta receta,
aplicando la corrección de VH, y correr `dataset_qa.py` sobre ellos.

## Cómo reproducirlo

Desde la raíz del repositorio, con el entorno de [labels.md](labels.md):

```
python scripts/labels.py            # bloques y etiquetas
python scripts/esa_composites.py    # lee 3,5 GB de AWS y escribe 2,8 GB
python scripts/patches.py           # catálogo de parches y estadísticas de las bandas (15 s)
python scripts/dataset_qa.py        # control de calidad (15 s)
python scripts/manifest.py --check  # las descargas y los ficheros de ESA son los mismos que aquí
```

En total ocupa ~6,2 GB: 3,4 de las descargas para las etiquetas y 2,8 de los compuestos. Los dos primeros pasos
continúan donde iban si se interrumpen. `esa_composites.py` tarda lo que la conexión en bajar 3,5 GB; el cálculo, con 8
procesos, son unos 2 minutos. Con `--all` en los tres scripts del medio, el dataset cubre los 705 bloques: se leen
7,5 GB y se escriben 8,5 GB. `notebooks/03_dataset.ipynb` muestra los recuentos, el control de calidad y un parche de
cada tipo.
