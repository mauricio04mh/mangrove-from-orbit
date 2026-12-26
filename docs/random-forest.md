# Random Forest: mapa de manglar de 2020

Etapa 3 de `lineas-de-trabajo.pdf` (versión 4), parte Random Forest: el modelo clásico, rápido y fácil de
interpretar, que da el primer mapa de 2020 y es la base contra la que se compara la U-Net. Entrena con los compuestos
de la temporada seca 2019-20 y la etiqueta de 2020 de los 49 bloques de `data/processed/blocks.csv`.

## Cómo ejecutarlo

Desde la raíz del repositorio, con las etiquetas (`scripts/labels.py`) y los compuestos de 2019-20
(`scripts/composites.py 2019-20`) ya en `data/processed/`:

```
python scripts/dem.py          # elevación de cada bloque (Copernicus DEM, ~0,1 GB una sola vez)
python scripts/rf_samples.py   # píxeles de entrenamiento, de validación cruzada y de val (segundos)
python scripts/rf_train.py     # validación cruzada, modelo y umbral (unos 40 minutos con 20 núcleos)
python scripts/rf_predict.py   # mapas 2019-20 de los 49 bloques (minutos)
python scripts/rf_test.py      # puntuación en test y áreas por zona y región
python scripts/rf_predict.py --season 2024-25   # el mismo modelo sobre otra temporada, si están sus compuestos
python scripts/rf_predict.py --season 2017-18
python scripts/rf_test.py      # otra vez, para la tabla de áreas por temporada
```

Cada script salta lo que ya está hecho con el modelo actual, así que se puede volver a ejecutar tras una interrupción.
El modelo queda en `models/rf.joblib` (fuera de git) y los mapas en `data/processed/predictions/rf/<temporada>/`.

## Cada lugar cuenta una vez

Los tiles de Sentinel-2 vecinos se solapan unos 10 km, así que 8 pares de los 49 bloques cubren el mismo terreno
(179 km², todos dentro de una misma zona y partición: ninguno toca test). `mangrove.dataset.counted()` da cada píxel
al bloque cuyo centro está más cerca (en empate, al de id menor). Las muestras, las puntuaciones y las áreas usan solo
los píxeles que cuentan en su bloque. `reports/tables/labels_by_zone.csv` suma los solapes dos veces: con cada lugar
una vez, la etiqueta tiene 8269 ha de manglar en Broa (tabla: 8628), 8457 en Cayos (9474) y 8394 en val (8898).

## Variables

Las del píxel (`mangrove.rf.FEATURES`, 15):

- las 6 bandas del compuesto: azul, verde, rojo, NIR, SWIR1 y SWIR2 (reflectancia de superficie);
- 9 índices espectrales: NDVI, MNDWI, MVI, CMRI, NDMI, NBR, EVI, SAVI y GCI. Se dejan fuera ARVI (un NDVI corregido
  por la atmósfera, que la reflectancia de superficie ya está), NDWI (CMRI ya lo contiene) y SIPI (su denominador,
  NIR − rojo, se acerca a 0 sobre agua y suelo desnudo).

La reflectancia por debajo de 0 se lleva a 0 antes de nada. Sobre agua oscura la corrección atmosférica deja el NIR un
poco por debajo de 0 (en el 8 % de los píxeles de 2019-20, casi todos mar), y un denominador negativo cambia el signo
de un índice normalizado: el mar tendría NDVI por encima de 1 y pasaría por vegetación densa.

Las que miran alrededor del píxel (`mangrove.rf.SPATIAL_FEATURES`, 4), calculadas sobre el bloque entero:

- **elevación**: Copernicus DEM GLO-30 llevado a la cuadrícula de 10 m (`scripts/dem.py`). Es un modelo de
  superficie de 2011–2015: sobre el manglar mide la copa (mediana 2,7 m frente a 0 m del resto) y es el mismo mapa en
  todas las temporadas, así que un manglar perdido después sigue "en pie" en él;
- **distancia al agua**: metros hasta el agua abierta más cercana (MNDWI > 0) del mismo compuesto, con tope de 3 km
  (el 99 % del manglar está más cerca). El agua de fuera del bloque cuenta donde otro bloque la cubre; en los bordes de
  las zonas puede salir más larga de lo que es (en 2019-20, en el 1,8 % del manglar etiquetado y el 15 % del resto);
- **textura**: desviación estándar del NIR y del NDVI en la ventana de 5 × 5 píxeles alrededor de cada píxel.

## Muestras

`scripts/rf_samples.py` sortea los píxeles una vez para que el entrenamiento no vuelva a leer los bloques:

- `train.npz`: 200.000 píxeles de manglar y 200.000 sin manglar de los 26 bloques de entrenamiento. Los negativos se
  reparten por estratos para que el modelo vea lo que puede confundir: 45 % cerca del manglar (a menos de 300 m de
  algo que GMW o WorldCover llaman manglar), 35 % vegetación (NDVI ≥ 0,2) y 20 % el resto (agua, suelo desnudo,
  salinas). Al natural serían 19 %, 42 % y 39 %.
- `zones.npz`: 500.000 píxeles al azar de cada zona de entrenamiento, con el manglar en su proporción real, para
  puntuar la validación cruzada.
- `val.npz`: 1.000.000 de píxeles al azar de los 8 bloques de val, para elegir el umbral.

## Entrenamiento

`scripts/rf_train.py` hace los pasos 2 a 5 de la etapa:

1. **Validación cruzada espacial en cuatro zonas.** El bosque se puntúa siempre en una zona de la que no aprendió:
   cada zona de entrenamiento (Broa, Cayos, Gran Humedal) se deja fuera por turno y el bosque aprende de las otras
   dos; en la cuarta vuelta aprende de las tres y se puntúa en val. Los píxeles vecinos se parecen, así que puntuar
   con píxeles de las zonas de entrenamiento daría un resultado mejor que el real en una zona nueva. Las cuatro zonas
   son dos de cada región (Zapata: Broa y val; el norte: Cayos y Gran Humedal), así que ninguna región pesa más al
   elegir. Con las tres zonas de entrenamiento solas, dos de ellas en el norte, la primera versión eligió variables
   que funcionan en el norte y peor en Zapata, donde están val y la mayor parte de test (ver Resultados). La
   confusión de cada zona se divide por sus píxeles, para que pesen igual, y las cuatro se suman; la puntuación es el
   IoU en el umbral donde es más alto: un solo umbral para todas, como tiene el mapa.
2. **Hiperparámetros**, con todas las variables: 12 combinaciones de `min_samples_leaf`, `max_features` y
   `max_depth`, con 50, 100 y 200 árboles. Se elige el bosque más pequeño entre los que quedan a menos de 0,002 del
   mejor IoU.
3. **Variables**, con esos hiperparámetros: las espectrales solas o con elevación, distancia al agua y textura, en
   todas las combinaciones, y las bandas solas como referencia. Se elige el conjunto con menos variables entre los que
   quedan a menos de 0,002 del mejor. La U-Net de la etapa 4 debe usar las mismas.
4. **Umbral**: el bosque elegido se ajusta con toda la muestra de entrenamiento (es el de la vuelta de val) y su
   umbral es el de mayor IoU en val. La muestra tiene 50 % de manglar y val cerca del 11 %, así que el mejor umbral no
   es 0,5. Las puntuaciones de val son optimistas, porque val ayudó a elegir y fijó el umbral; test se puntúa una sola
   vez.
5. **Referencias e importancia**: un umbral sobre un solo índice (MVI, NDVI) elegido también en val, y la importancia
   por permutación de cada variable sobre val.

`scripts/rf_predict.py` hace el paso 6 (filtro de mayoría de 3 × 3, que se aplica solo si sube el IoU de los bloques
de val) y el 7 (mapa de los 49 bloques). `scripts/rf_test.py` puntúa test una sola vez y suma las áreas.

## Resultados

Tablas en `reports/tables/rf_*.csv`. La validación cruzada en cuatro zonas eligió lo mismo que la primera versión
(ver más abajo): 50 árboles, `min_samples_leaf` 1, `max_features` `sqrt` y sin límite de profundidad (los 12
hiperparámetros quedan entre 0,61 y 0,63 de IoU), y estas variables:

| Variables | IoU (4 zonas) | Gran Humedal | Cayos | Broa | val |
|---|---|---|---|---|---|
| bandas (6) | 0,527 | 0,719 | 0,756 | 0,273 | 0,550 |
| espectrales (15) | 0,525 | 0,717 | 0,778 | 0,262 | 0,558 |
| + elevación | 0,573 | 0,770 | 0,802 | 0,299 | 0,583 |
| + distancia al agua | 0,597 | 0,749 | 0,786 | 0,359 | 0,537 |
| + textura | 0,532 | 0,696 | 0,754 | 0,281 | 0,582 |
| **+ elevación + distancia al agua (elegido)** | **0,634** | 0,787 | 0,835 | 0,393 | 0,534 |
| + elevación + textura | 0,570 | 0,743 | 0,791 | 0,307 | 0,594 |
| + distancia al agua + textura | 0,591 | 0,724 | 0,778 | 0,363 | 0,550 |
| todas (19) | 0,628 | 0,764 | 0,829 | 0,399 | 0,538 |

Broa, aprendiendo solo del norte, es la zona más difícil, y la distancia al agua es lo que más la mejora; en val, con
Broa entre las zonas de entrenamiento, la distancia al agua resta un poco. Las variables que más pesan
(importancia por permutación en val) son SWIR1, MNDWI, la distancia al agua, MVI y SWIR2.

**Val** (umbral 0,25, elegido en val): IoU 0,552 (0,559 con el filtro de mayoría, que se aplica), precisión 0,78,
exhaustividad 0,66. Ahí el bosque queda por debajo del umbral sobre MVI (0,605) y por encima del de NDVI (0,475).

**Test** (13 bloques, puntuado una sola vez; intervalos del 95 % remuestreando bloques):

| Zona | Random Forest | MVI ≥ 2,25 | NDVI ≥ 0,78 |
|---|---|---|---|
| Todo test | **0,723** (0,627–0,818) | 0,571 (0,520–0,636) | 0,446 (0,291–0,572) |
| Zapata: costa sur y bahía de Cochinos (10) | **0,682** (0,569–0,778) | 0,582 | 0,543 |
| Norte: Jardines del Rey (3) | **0,865** (0,689–0,973) | 0,524 | 0,100 |

En test el bosque supera a los índices con holgura. Su exhaustividad es 0,996 y su precisión 0,72: casi no deja
manglar sin marcar, pero marca de más.

**Áreas** (cada lugar una vez, `rf_area_by_zone.csv`): el mapa tiene 86.408 ha de manglar en los 49 bloques, frente a
61.877 ha de la etiqueta, 69.248 de GMW, 74.128 de WorldCover y 81.500 de cualquiera de los dos. En las zonas de test,
26.702 ha frente a 16.578 de la etiqueta. En val, en cambio, marca menos que la etiqueta (7.707 frente a 8.394 ha).

### Otras temporadas

El mismo modelo, con su umbral de 2019-20, mapea 2017-18 y 2024-25 a partir de sus propios compuestos (la
elevación es la misma en todas). `rf_area_by_season.csv` compara las áreas con GMW v4.1 de 2018, 2020 y 2025 sobre
los píxeles comparables: los que cuentan una vez y tienen datos y al menos 2 fechas limpias en las tres temporadas
(el 96,8 %; el 93,2 % en el norte, por 2017-18):

| Región | RF 2017-18 | RF 2019-20 | RF 2024-25 | GMW 2018 | GMW 2020 | GMW 2025 |
|---|---|---|---|---|---|---|
| Ciénaga de Zapata | 43.399 | 43.743 | 49.606 | 35.682 | 35.724 | 35.607 |
| Norte de Sancti Spíritus y Ciego de Ávila | 47.092 | 37.526 | 38.059 | 27.615 | 26.882 | 28.174 |

GMW apenas cambia (±5 %), y el bosque sí: +13 % en Zapata en 2024-25 (+43 % en val) y +25 % en el norte en
2017-18 (+40 % en Gran Humedal). No parecen cambios del manglar: el huracán Irma dañó la costa norte en septiembre
de 2017, así que en 2017-18 cabría esperar menos manglar allí, no más. Lo más probable es que el bosque responda a
diferencias entre los compuestos (sus fechas, el estado de la vegetación) y que el umbral bajo las amplifique. Así
como están, estos mapas no sirven para medir el cambio.

### Primera versión: validación cruzada en las tres zonas de entrenamiento

Con las tres zonas de entrenamiento solas (dos del norte y una de Zapata), la validación cruzada eligió 50 árboles,
`min_samples_leaf` 1, `max_features` `sqrt` y sin límite de profundidad, y las variables espectrales con elevación y
distancia al agua (IoU 0,656). En val, ese bosque se quedó por debajo de un umbral sobre un solo índice:

| Método (umbral elegido en val) | IoU en val |
|---|---|
| Random Forest | 0,552 |
| MVI ≥ 2,25 | 0,605 |
| NDVI ≥ 0,78 | 0,475 |

La causa es la diferencia entre regiones. Zapata es el 23 % de la muestra de entrenamiento y val es todo Zapata:

- dejando fuera Broa (la única zona de Zapata en entrenamiento) el IoU fue 0,41, frente a 0,76–0,83 en las zonas
  del norte;
- entrenado solo con Broa, el bosque de variables espectrales dio 0,613 en val; entrenado solo con el norte,
  0,40–0,52;
- la validación cruzada y val no coincidieron en las variables: la distancia al agua subió el IoU de la validación
  cruzada (+0,09) y bajó un poco el de val; la textura, al revés. La elevación ayudó en las dos;
- el mejor umbral fue 0,47 en la validación cruzada y 0,25 en val;
- pesar las dos regiones por igual al entrenar no lo arregló (0,55–0,61 en val).

Por eso la versión final elige con cuatro zonas, dos de cada región.

## Limitaciones conocidas

- **El umbral elegido en val no sirve igual para las demás zonas.** En val el bosque se queda corto (exhaustividad
  0,66) y el umbral que mejor le va es bajo, 0,25; en test, con ese umbral, marca de más (precisión 0,72) y las áreas
  salen infladas: un 61 % por encima de la etiqueta en las zonas de test. La validación cruzada daba 0,41. Las áreas
  de este mapa sobrestiman el manglar y conviene leerlas con eso en mente. Cambiar el umbral ahora sería elegirlo
  después de ver test, así que el resultado oficial de test es el de 0,25.
- La etiqueta es el acuerdo entre GMW y WorldCover, y WorldCover se clasificó con imágenes Sentinel-2 de 2020 como
  estas: las puntuaciones miden el acuerdo con esos mapas, no la exactitud en el terreno, que miden los puntos de
  validación de la etapa 7.
- **Los mapas de otras temporadas no sirven para medir el cambio** tal como están: el área del bosque varía entre
  temporadas un 13–25 % por región (hasta un 43 % en una zona) donde GMW se mantiene (ver Otras temporadas). Además,
  la elevación es de 2011–2015 y no cambia entre temporadas: puede ocultar pérdidas de manglar.
- En 2017-18 hubo pocas fechas limpias en algunos bloques: `docs/composites.md` aconseja descartar los píxeles con
  menos de 2 antes de comparar temporadas.
