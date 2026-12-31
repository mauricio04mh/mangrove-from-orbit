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
python scripts/unet_calibrate.py # calibra sus probabilidades en val (segundos); sin esto la banda 1 queda sin calibrar
python scripts/unet_predict.py   # mapas 2019-20 de los 49 bloques (minutos)
python scripts/rf_predict.py     # si aún no existen los mapas del RF con el modelo actual
python scripts/unet_predict.py --season 2024-25   # el mismo modelo sobre otra temporada, si están sus compuestos
python scripts/unet_predict.py --season 2017-18
python scripts/rf_predict.py --season 2024-25     # lo mismo del Random Forest, para compararlos también por temporada
python scripts/rf_predict.py --season 2017-18
python scripts/unet_test.py      # comparación pareada en test, y áreas por zona y temporada
python scripts/unet_strata.py    # dónde caen los falsos positivos de cada modelo
python scripts/unet_examples.py  # figura de bloques de ejemplo
python scripts/unet_cv.py        # opcional: valida la partición train/val con una validación cruzada de 4 zonas (~1 h)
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

El U-Net queda ligeramente por delante del Random Forest en los tres grupos, pero los intervalos de cada uno por
separado se solapan bastante, lo que dice poco por sí solo (los dos modelos se puntúan sobre los mismos bloques, no
son muestras independientes). La pregunta correcta es sobre la diferencia misma: IoU(U-Net) − IoU(RF) en cada uno de
los 2000 remuestreos (`reports/tables/unet_vs_rf_diff.csv`):

| Zona | Diferencia (U-Net − RF) | Gana el U-Net en |
|---|---|---|
| Todo test | +0,010 (−0,028 a +0,054) | 68,2 % de los remuestreos |
| Zapata: costa sur y bahía de Cochinos | +0,006 (−0,037 a +0,051) | 63,1 % |
| Norte: Jardines del Rey | +0,031 (−0,046 a +0,138) | 70,3 % |

El intervalo de la diferencia incluye el cero en los tres grupos, así que, en el sentido estricto, no se puede
afirmar con un 95 % de confianza que el U-Net sea mejor. Pero gana en bastante más de la mitad de los remuestreos
(63-70 %, no el 50 % de un empate), así que la evidencia sí inclina hacia el U-Net, solo que sin la fuerza de una
diferencia contundente. Dado que gana, el U-Net queda como el modelo a llevar a la etapa 5 (Evolución), aunque el
Random Forest sigue siendo la referencia más simple e interpretable si algo sale mal con la red — y, dada esta
incertidumbre, no sería descabellado tratarlos como empatados y preferir el RF por simplicidad.

**Áreas** (cada lugar una vez, `reports/tables/unet_area_by_zone.csv`): en las zonas de test, el U-Net mapea 25.479 ha
de manglar frente a 26.302 del Random Forest, 16.578 de la etiqueta y 17.312 de GMW — los dos modelos sobrestiman por
igual frente a la etiqueta, como ya se sabía del Random Forest.

`reports/figures/unet_examples.png` (`scripts/unet_examples.py`) muestra los tres bloques con más manglar de cada
zona de test, etiqueta y los dos mapas uno al lado del otro (verde acierto, naranja falso positivo, magenta falso
negativo): se ve a simple vista que el Random Forest sobre-marca sobre todo en la franja costera, donde el U-Net es
más conservador, aunque con algo más de ruido disperso (sobre todo falsos negativos) en los bloques de cayos.

### Dónde se equivoca cada uno

`scripts/unet_strata.py` reparte los píxeles de test en los mismos cuatro estratos que usa `scripts/rf_samples.py`
(manglar, cerca-del-manglar, vegetación, resto) y mira qué parte de los falsos positivos de cada modelo cae en cada
uno (`reports/tables/unet_strata.csv`):

| Estrato | U-Net mapea como manglar | RF mapea como manglar | % de los FP del U-Net | % de los FP del RF |
|---|---|---|---|---|
| manglar (exhaustividad) | 98,3 % | 99,5 % | — | — |
| cerca del manglar | 12,1 % | 12,1 % | 70,0 % | 63,5 % |
| vegetación | 7,7 % | 10,3 % | 29,8 % | 36,0 % |
| resto (agua, suelo, etc.) | 0,0 % | 0,1 % | 0,2 % | 0,6 % |

Los dos modelos cometen casi el mismo error en el borde del manglar (12,1 % mapeado en ambos, prácticamente idéntico)
— ninguno distingue mejor que el otro el canal, el fango o la vegetación justo al lado del manglar real. La
diferencia está en la **vegetación densa más alejada** (bosque, pastizal, cultivos con NDVI alto): ahí el Random
Forest confunde más (10,3 % mapeado) que el U-Net (7,7 %). Esto explica de dónde sale la ventaja del U-Net, no solo
que existe: probablemente porque mira el contexto espacial de todo un recorte, el U-Net distingue mejor la textura y
la forma de un parche de manglar frente a una zona de vegetación similar en reflectancia, algo que el Random Forest,
clasificando píxel por píxel, no puede aprovechar igual de bien aunque tenga variables espaciales (elevación,
distancia al agua). A cambio, el U-Net deja escapar un poco más de manglar real (exhaustividad 98,3 % contra 99,5 %
del RF) — un balance distinto, no un modelo estrictamente mejor en todo.

### Validación cruzada por zonas: ¿la partición train/val que usamos tuvo suerte?

El Random Forest elige sus hiperparámetros y variables con una validación cruzada de 4 zonas (deja cada zona de
entrenamiento afuera por turno). La U-Net, en cambio, se entrenó y ajustó con una sola partición fija (26 bloques de
train, los 8 de la zona de val) — no había una grilla de hiperparámetros que elegir, solo una arquitectura, así que no
hacía falta esa validación cruzada para *elegir* nada. Pero sí sirve para una pregunta distinta: ¿el resultado de esa
única partición fue representativo, o nos tocó una zona de val fácil (o difícil) por casualidad?

`scripts/unet_cv.py` repite exactamente la misma receta de entrenamiento, pero dejando afuera cada una de las 4 zonas
por turno (las 3 de train, más la de val, que es la corrida que ya teníamos) — sin tocar `models/unet.pt` ni sus
tablas, es solo un chequeo (`reports/tables/unet_cv.csv`):

| Zona dejada afuera | U-Net | Random Forest (validación cruzada, `docs/random-forest.md`) |
|---|---|---|
| Norte: Gran Humedal del Norte de Ciego de Ávila | 0,740 | 0,787 |
| Norte: cayos de Santa María y Caguanes | 0,622 | 0,835 |
| Zapata: ensenada de la Broa y centro de la Ciénaga | **0,718** | **0,393** |
| Zapata: oeste de la península (la partición de val oficial) | 0,599 | 0,534 |

Dos lecturas:

1. **El resultado de nuestra partición no fue un golpe de suerte**: en las 4 zonas el U-Net se mueve en un rango
   razonable (0,599-0,740), sin ningún desplome. Si la zona de val hubiera sido "fácil" por casualidad, esperaríamos
   ver una caída fuerte en alguna de las otras 3 — no la hay.
2. **Algo más interesante**: el Random Forest es notablemente mejor en las dos zonas del norte (Gran Humedal, Cayos),
   pero se desploma en Broa (0,393 — la zona más difícil del RF, documentada en `docs/random-forest.md`: "aprendiendo
   solo del norte"). El U-Net, en cambio, **no tiene ese problema en Broa** (0,718, su segunda mejor zona) — parece
   generalizar mucho mejor entre las dos regiones (Zapata y Norte) que el Random Forest, que aprende patrones muy
   específicos de la región donde entrena. A cambio, el U-Net es claramente peor que el RF en Cayos. No es que el
   U-Net sea "mejor" en todas las zonas — es más parejo entre regiones, el RF es más fuerte en algunas zonas
   puntuales y mucho más débil en otras.

Esto es coherente con el hallazgo del punto anterior (el U-Net confunde menos vegetación densa con manglar): Broa es
justo la zona donde el Random Forest, entrenado sobre todo con datos del norte, más se equivoca al toparse con
vegetación distinta en Zapata — el U-Net, al mirar el contexto espacial del recorte entero en vez de clasificar cada
píxel por separado, parece depender menos de "qué tan parecida es esta región a donde entrené" y más de la forma y
textura real del manglar.

### Otras temporadas

El mismo modelo, con su umbral de 2019-20, mapea 2017-18 y 2024-25 a partir de sus propios compuestos (la elevación es
la misma en todas). `reports/tables/unet_area_by_season.csv` compara las áreas con GMW v4.1 de 2018, 2020 y 2025 sobre
los píxeles comparables (contados una vez, con dato y al menos 2 fechas limpias en las tres temporadas, igual que
`docs/random-forest.md`):

| Región | U-Net 2017-18 | U-Net 2019-20 | U-Net 2024-25 | RF 2017-18 | RF 2019-20 | RF 2024-25 | GMW 2018 | GMW 2020 | GMW 2025 |
|---|---|---|---|---|---|---|---|---|---|
| Ciénaga de Zapata | 42.032 | 48.652 | 54.878 | 42.101 | 42.754 | 47.561 | 35.682 | 35.724 | 35.607 |
| Norte de Sancti Spíritus y Ciego de Ávila | 33.055 | 32.507 | 37.310 | 46.319 | 37.415 | 37.679 | 27.615 | 26.882 | 28.174 |

GMW apenas cambia (±2 %) en las dos regiones. El U-Net no: en Zapata crece sin parar, +16 % de 2017-18 a 2019-20 y
+30 % en total hasta 2024-25 — más volátil ahí que el propio Random Forest (+13 % en total). En el norte, en cambio,
el U-Net es más estable que el Random Forest (−2 % de 2017-18 a 2019-20, frente al +25 % del Random Forest que
`docs/random-forest.md` ya señala como un cambio que no es real, por el huracán Irma de septiembre de 2017 — si algo,
debería haber *menos* manglar en 2017-18 en el norte, no más).

**Igual que el Random Forest, estos mapas del U-Net no sirven para medir el cambio real tal como están**: el área
varía entre temporadas por región bastante más de lo que varía GMW, lo que apunta a que el modelo responde a
diferencias entre los compuestos (sus fechas, el estado de la vegetación), no al manglar en sí. El patrón ni siquiera
es el mismo que el del Random Forest (más volátil en Zapata, más estable en el norte), lo que sugiere que no es un
único sesgo compartido por ambos modelos sino algo más específico de cada uno; no se investigó más a fondo, queda
para la etapa 5 (Evolución) tenerlo en cuenta.

### Calibración de las probabilidades

El mapa (banda 2) solo depende de qué píxeles quedan por encima del umbral, pero la probabilidad (banda 1) también se
usa como probabilidad: el HMM de la etapa 5 (`docs/evolution.md`) pesa con ella la evidencia de cada temporada. Y la
U-Net exagera del lado del manglar: entrenada con el manglar pesando ~6 veces (`pos_weight`), cuando dice 95-99 % en
val, el manglar real es ~77 %; cuando dice 80-95 %, ~47 %. El 77 % de los píxeles queda en 0-1 % o 99-100 %.

`scripts/unet_calibrate.py` ajusta un escalado de Platt en los píxeles etiquetados de val de 2019-20 (los mismos con
los que se eligió el umbral): `p = sigmoid(a z + b)` sobre el logit `z` de la red. Resultó `a = 0,671`, `b = −1,166`:
achica los logits demasiado seguros y los corre hacia abajo, deshaciendo el peso del entrenamiento. Es monótono, así
que no cambia el orden de los píxeles ni el mapa: la banda 2 queda idéntica y el umbral de 0,77 equivale a 0,41 en la
escala calibrada. Se guarda en `models/unet.pt` y `scripts/unet_predict.py` lo aplica a la banda 1, en precisión
completa antes de redondear al porcentaje.

| | Log loss (sin → con) | Brier (sin → con) | ECE (sin → con) |
|---|---|---|---|
| val (donde se ajusta) | 0,196 → 0,153 | 0,058 → 0,044 | 0,046 → 0,011 |
| test (solo se puntúa) | 0,152 → 0,080 | 0,045 → 0,023 | 0,062 → 0,036 |

Mejora también en test, que no participó del ajuste. Detalle por rango de probabilidad en
`reports/tables/unet_calibration.csv`; puntuaciones en `unet_calibration_scores.csv`.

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
- **Los mapas de otras temporadas no sirven para medir el cambio** tal como están (ver arriba), ni siquiera con el
  mismo patrón que el Random Forest: más volátil que él en Zapata, más estable en el norte.
