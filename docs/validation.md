# Muestra de validación

Puntos que el equipo etiqueta a mano sobre imágenes de alta resolución. Con ellos se mide la exactitud de los mapas
(GMW, WorldCover, HGMF, la etiqueta de 2020 y, más adelante, nuestros modelos) y se estima el área de manglar de Cuba
en 2020 con intervalos de confianza. Es la referencia independiente que no pueden ser las etiquetas, porque salen de
esos mismos mapas. No tiene que ver con la región `val` de las particiones.

## Diseño

Es un muestreo aleatorio estratificado de 700 píxeles de 10 m (Olofsson et al., 2014), extraído una sola vez con
`scripts/validation_sample.py`. Los estratos dependen de cuántos mapas ven manglar en el píxel y, si no lo ve
ninguno, de a qué distancia queda el manglar más cercano de alguno de ellos:

| Estrato | Píxeles |
|---|---|
| `three_maps` | Los tres mapas ven manglar |
| `two_maps` | Lo ven dos |
| `one_map` | Lo ve uno |
| `within_300m` | No lo ve ninguno, pero alguno ve manglar a 300 m o menos |
| `within_1km` | No lo ve ninguno, y el manglar más cercano de alguno está a entre 300 m y 1 km |

Lo que queda a más de 1 km del manglar de todos los mapas (4,9 millones de ha de los bloques) se da por no manglar y
no se muestrea. Las distancias son euclídeas y tienen en cuenta el manglar de los bloques vecinos.

Cada estrato se divide además entre la región de prueba (`test`) y el resto de Cuba (`rest`). Así los modelos se
pueden evaluar en la región de prueba con bastantes puntos: hay 200 allí y 500 en el resto. Dentro de cada región, los
puntos se reparten entre los estratos con la asignación de Neyman: según su área y la proporción de manglar que se
supone en cada uno, con al menos 30 puntos por estrato (`annotations/validation_strata.csv`).

| Región | Estrato | Área (ha) | Manglar supuesto | Puntos |
|---|---|---|---|---|
| `test` | `three_maps` | 60.477 | 95 % | 37 |
| `test` | `two_maps` | 20.637 | 70 % | 30 |
| `test` | `one_map` | 16.851 | 35 % | 30 |
| `test` | `within_300m` | 87.182 | 5 % | 54 |
| `test` | `within_1km` | 123.965 | 2 % | 49 |
| `rest` | `three_maps` | 242.495 | 95 % | 67 |
| `rest` | `two_maps` | 90.022 | 70 % | 52 |
| `rest` | `one_map` | 111.697 | 35 % | 68 |
| `rest` | `within_300m` | 565.802 | 5 % | 157 |
| `rest` | `within_1km` | 874.349 | 2 % | 156 |
| Total | | 2.193.477 | | 700 |

Con esas proporciones, el intervalo de confianza del 95 % del área de manglar sería de ±35.700 ha (7,7 %) en Cuba y
de ±9.300 ha (11 %) en la región de prueba. Hay que recalcularlo después del piloto con las proporciones observadas.

El simulacro de `reports/tables/validation_dry_run.csv` comprueba la muestra y los cálculos antes de etiquetar. Toma
cada mapa como si fuera la verdad en los 700 puntos y compara lo que estimaría la muestra (el área del mapa y la
exactitud de la etiqueta de 2020 frente a él) con el valor exacto, calculado sobre todos los píxeles. Las 24
estimaciones contienen el valor exacto en su intervalo del 95 %.

## Ficheros

| Fichero | Qué es |
|---|---|
| `annotations/validation_points.csv` | Id, posición, región y estrato de cada punto. **Dice qué ven los mapas: no lo abras mientras etiquetas.** |
| `annotations/validation_strata.csv` | Píxeles, área, manglar supuesto y puntos de cada estrato |
| `annotations/validation_points.kml` | Los puntos con su píxel de 10 m y la ventana de 3 × 3 píxeles (30 m), en una carpeta por persona |
| `annotations/labels/labeller_<k>.csv` | La hoja de cada persona |
| `annotations/labels/adjudication.csv` | Lo que se decide en los desacuerdos (se crea al resolver el primero) |

## Reparto

- **Piloto**: las cinco personas etiquetan los puntos P0001 a P0050.
- **Resto**: cada punto lo etiquetan dos personas, rotando por las 10 parejas posibles (65 puntos por pareja).

Cada hoja tiene 310 puntos: los 50 del piloto y 260 más. El equipo acuerda qué número es cada persona.

## Cómo etiquetar

1. Abre `validation_points.kml` en Google Earth Pro y activa las imágenes históricas (también sirve Esri World
   Imagery Wayback). Usa la imagen de alta resolución más cercana a 2020, a ser posible de 2019 a 2021.
2. Mientras etiquetas, no mires los mapas de manglar (GMW, WorldCover, HGMF, nuestras etiquetas o predicciones), ni
   `validation_points.csv`, ni las hojas de los demás.
3. Recorre tu hoja en orden de id y rellena, para cada punto:

| Columna | Qué poner |
|---|---|
| `cover` | Lo que cubre la mayor parte del cuadrado de 10 m: `mangrove`, `swamp_forest`, `other_vegetation`, `water` o `bare` |
| `confidence` | `high`, `medium` o `low` |
| `image_date` | Fecha de la imagen usada, `AAAA-MM` |
| `homogeneous_3x3` | `1` si todo el cuadrado de 30 m tiene la misma cobertura; `0` si no |
| `notes` | Lo que ayude a revisar el punto |

Las coberturas son estas:

- `mangrove`: bosque o matorral de mangle rojo (*Rhizophora mangle*), mangle prieto (*Avicennia germinans*) o patabán
  (*Laguncularia racemosa*), incluido el manglar bajo o achaparrado.
- `swamp_forest`: yana (*Conocarpus erectus*) o bosque mixto de ciénaga. El equipo aún no ha decidido si cuentan como
  manglar; mientras tanto, no cuentan (`MANGROVE` en `scripts/validation_accuracy.py`).
- `other_vegetation`: otro bosque, matorral, herbazal o cultivo.
- `water`: mar, laguna, canal o río.
- `bare`: arena, salina, suelo desnudo, construcciones o caminos.

Guarda la hoja como CSV. Mejor en UTF-8 y separada por comas, pero también se aceptan las hojas de cálculo en
español, que separan con `;`. Haz un commit con ella al terminar cada tanda.

## Piloto y desacuerdos

- **Después del piloto**: las cinco personas comparan sus respuestas y discuten los desacuerdos. Luego ajustan estas
  instrucciones y anotan en `adjudication.csv` (`id`, `cover`, `notes`) la cobertura acordada de cada punto en
  disputa. Solo entonces siguen con el resto.
- **Después del resto**: si las dos personas de un punto no coinciden en si es manglar, decide una tercera y lo anota
  en `adjudication.csv`.

## Resultados

`python scripts/validation_accuracy.py` escribe `reports/tables/validation_accuracy.csv` para toda Cuba y para la
región de prueba. Para cada mapa da:

- el área mapeada;
- el área de manglar de la referencia;
- la exactitud global, del usuario y del productor, con intervalos de confianza del 95 %.

La referencia de un punto es lo que dicen sus etiquetadores si coinciden en si es manglar (al menos dos), o lo que
diga `adjudication.csv`. Como los estratos no son las clases de ningún mapa, las estimaciones siguen a Stehman
(2014). La exactitud global se mide en la zona muestreada (a 1 km o menos del manglar de algún mapa). Hacen falta al
menos dos puntos con referencia en cada estrato.

Los puntos están en orden aleatorio. Si no da tiempo a etiquetarlos todos, los ya etiquetados siguen siendo una
muestra aleatoria de cada estrato.

## Limitaciones

- **Más allá de 1 km.** Se da por no manglar sin comprobarlo.
- **Posición.** El píxel de 10 m y la imagen de alta resolución pueden estar desplazados unos metros.
  `homogeneous_3x3` permite repetir el cálculo solo con los puntos homogéneos.
- **Fechas.** Las imágenes no siempre son de 2020; por eso se anota la fecha.
- **Intervalos aproximados.** Con pocos puntos de manglar en estratos grandes (`within_300m`, `within_1km`), pueden
  quedarse algo cortos. En simulaciones, un estrato con un 2 % de manglar y 120 puntos da intervalos del 95 % que
  aciertan un 89-92 % de las veces.
- **Cambio.** La muestra no sirve para validar el cambio entre 2018 y 2025: el cambio es raro y necesita estratos
  propios, que llegarán con esa etapa.

## Referencias

- Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E. y Wulder, M. A. (2014). Good practices for
  estimating area and assessing accuracy of land change. *Remote Sensing of Environment*, 148, 42-57.
- Stehman, S. V. (2014). Estimating area and map accuracy for stratified random sampling when the strata are
  different from the map classes. *International Journal of Remote Sensing*, 35(13), 4923-4939.
