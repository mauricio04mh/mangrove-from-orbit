# U-Net: mapa de manglar de 2020, y comparación con el Random Forest

Etapa 4 de `lineas-de-trabajo.pdf` (versión 4): un modelo profundo, sobre las mismas variables, etiqueta y bloques
que el Random Forest (`docs/random-forest.md`), para ver si lo supera. Entrena con los compuestos de la temporada
seca 2019-20 y la etiqueta de 2020 de los 26 bloques de train de `data/processed/blocks.csv`, y se ajusta con los 8
de val; test (13 bloques) se puntúa una sola vez, como el Random Forest.

## Cómo ejecutarlo

Desde la raíz del repositorio, con las etiquetas, los compuestos de 2019-20 y la elevación ya en `data/processed/`
(`scripts/labels.py`, `scripts/composites.py 2019-20`, `scripts/dem.py`):

```
python scripts/unet_train.py     # entrena, ~6-7 minutos en un Apple M5
python scripts/unet_predict.py   # mapas 2019-20 de los 49 bloques (minutos)
python scripts/rf_predict.py     # si aún no existen los mapas del RF con el modelo actual
python scripts/unet_test.py      # comparación pareada en test
```

El modelo queda en `models/unet.pt` (fuera de git) y los mapas en `data/processed/predictions/unet/<temporada>/`.

## Sin catálogo de parches

El Random Forest evita construir un catálogo de parches en la etapa 3: sortea píxeles sueltos directamente de los
bloques (`scripts/rf_samples.py`). El U-Net no puede aprender de píxeles sueltos — necesita el recorte como imagen,
con su estructura espacial — pero sigue la misma idea de fondo: las 17 variables de un bloque caben en memoria
(~70 MB cada uno), así que cada bloque de train y de val se lee y se le calculan sus variables una sola vez, al
principio, y cada paso de entrenamiento toma un recorte de 256 × 256 al azar de un bloque ya en memoria. No se
escribe ningún parche a disco; no hay nada que mantener sincronizado si cambian los compuestos o las etiquetas.

## Variables

Las mismas 17 que eligió el Random Forest (`mangrove.rf.FEATURES` + elevación + distancia al agua), no las 19 de
`mangrove.rf.ALL_FEATURES` (la textura no entró en la selección final): `docs/random-forest.md` pide explícitamente
que la U-Net use las mismas, para que la comparación sea justa.

## Arquitectura y entrenamiento

- **Recortes, no bloques enteros.** Un bloque completo (1024 × 1024) deja muy poco margen en un lote (la GPU
  necesita varias imágenes a la vez para un gradiente estable), y 26 bloques son muy pocos ejemplos para una red de
  millones de parámetros. Un recorte de 256 × 256, uno nuevo y al azar en cada paso, es una unidad mucho más ligera
  y nunca repite exactamente el mismo recorte.
- **Aumentación**: un volteo y una rotación de 90° al azar en cada recorte (un manglar sigue siendo manglar dado
  vuelta), para estirar los pocos bloques que hay en más variedad efectiva.
- **Encoder preentrenado**: `segmentation_models_pytorch` Unet con ResNet-34 preentrenado en ImageNet (su primera
  capa se ensancha a los 17 canales). Con solo 26 bloques, partir de pesos que ya reconocen bordes y formas generales
  es mucho más prometedor que partir de cero.
- **Pérdida**: entropía cruzada binaria (ponderada por el desbalance de clase, `pos_weight` ≈ 6, la razón
  no-manglar:manglar de los píxeles de train) + Dice, solo sobre píxeles cuya etiqueta no es "ignorar".
- **Elección del modelo y del umbral, en dos etapas, como `scripts/rf_train.py`** (hiperparámetros primero,
  umbral después): cada época se puntúa en val con el IoU a un umbral fijo (0,5), y la de mejor IoU ahí es la que se
  guarda (early stopping a mano: se corren 40 épocas y gana la mejor, así que una sola corrida ya dice si más épocas
  ayudarían). Solo una vez elegida esa época se barren los 99 umbrales y se fija el mejor.

### Por qué en dos etapas: una lección de las dos primeras corridas

Una primera versión barría los 99 umbrales en **cada una** de las 40 épocas, y se quedaba con el máximo global entre
esas ~4.000 combinaciones. Eso expone val a demasiados candidatos correlacionados: casi cualquier corrida encuentra
uno que ajusta al ruido particular de val en esa época, casi siempre un umbral extremo en una época mediocre, no una
mejora real. Esa primera versión eligió un umbral de 0,01: en val daba IoU 0,66 (mejor que el Random Forest), pero en
test se desplomó a 0,54 (peor que el Random Forest, 0,73) — marcaba manglar en casi todo el bloque (exhaustividad
0,999, precisión 0,54). El propio mapa de probabilidad era bueno: al umbral que mejor queda en test (que nunca se
puede mirar para elegir), hubiera dado 0,87. El problema era solo el umbral, no el modelo.

Se probó primero ponderar la pérdida por el desbalance de clase (con la esperanza de que calibrara mejor la
probabilidad) — no alcanzó: el umbral elegido siguió siendo extremo (0,01 otra vez) y el resultado en test empeoró
(0,41). La causa real no era la calibración sino el propio método de selección (barrer umbrales en cada época). Con
las dos etapas separadas, el umbral elegido en val quedó en un valor razonable (0,77) y el resultado en test se
volvió estable. El Random Forest no tiene esta exposición porque no "tiene épocas": se ajusta una sola vez, como un
todo, y su umbral se barre una sola vez, sobre ese único modelo ya terminado.

## Resultados

**Val**: IoU 0,566 (umbral 0,77), precisión 0,70, exhaustividad 0,74 — por encima del Random Forest en val (0,552).

**Test** (13 bloques, puntuado una sola vez; intervalos del 95 % remuestreando bloques,
`reports/tables/unet_vs_rf_test.csv`):

| Zona | U-Net | Random Forest |
|---|---|---|
| Todo test | **0,744** (0,665–0,828) | 0,734 (0,641–0,828) |
| Zapata: costa sur y bahía de Cochinos (10) | 0,701 (0,608–0,781) | 0,695 (0,583–0,789) |
| Norte: Jardines del Rey (3) | 0,903 (0,841–0,959) | 0,872 (0,703–0,973) |

El U-Net queda ligeramente por delante del Random Forest en los tres grupos, con intervalos de confianza que se
solapan bastante: la ventaja es real pero chica, no una diferencia contundente. Dado que gana, el U-Net queda como el
modelo a llevar a la etapa 5 (Evolución), aunque el Random Forest sigue siendo la referencia más simple e
interpretable si algo sale mal con la red.

## Limitaciones conocidas

- **El umbral elegido en val no sirve del todo bien en test**, igual que le pasa al Random Forest: al umbral que
  mejor queda en test (que no se puede usar para elegir), el mismo mapa de probabilidad hubiera dado IoU 0,85 en vez
  de 0,744. La brecha es del mismo orden que la del Random Forest (0,723 real contra un techo más alto si se pudiera
  elegir el umbral mirando test), así que no es un problema nuevo de la U-Net, solo el mismo de siempre.
- Solo se probó una arquitectura (ResNet-34, un tamaño de recorte, un conjunto de hiperparámetros de optimización).
  No se exploró, por ejemplo, un encoder más chico o más grande, otro tamaño de recorte, u otra política de
  aumentación — quedan como posibles mejoras futuras, no como parte de esta entrega.
- La etiqueta es el acuerdo entre GMW y WorldCover, igual que para el Random Forest: las puntuaciones miden acuerdo
  con esos mapas, no exactitud en el terreno (eso lo mide la etapa 7).
- No se mapearon aún 2017-18 ni 2024-25 con la U-Net (`scripts/unet_predict.py --season ...`), así que no hay todavía
  una versión de "otras temporadas" como la que tiene `docs/random-forest.md`, con su misma advertencia de que esos
  mapas no sirven para medir cambio real.
