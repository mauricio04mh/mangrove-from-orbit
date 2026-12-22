# Imágenes: compuestos sin nubes por temporada seca

Etapa 2 de `lineas-de-trabajo.pdf`. Para cada bloque de `data/processed/blocks.csv` y cada temporada seca (del 1 de
noviembre al 30 de abril: `2017-18`, `2019-20` y `2024-25`) se arma una imagen sin nubes a partir de Sentinel-2
L2A (Colección 1, `sentinel-2-c1-l2a` en Earth Search). Lo hace `scripts/composites.py`.

## Cómo ejecutarlo

Desde la raíz del repositorio, con `data/processed/blocks.csv` ya generado por `scripts/labels.py`:

```
pip install numpy rasterio pyproj pystac-client
python scripts/composites.py 2019-20             # los 49 bloques de la temporada
python scripts/composites.py 2019-20 --limit 3   # los 3 bloques con más manglar, para probar
python scripts/composites.py 2024-25
python scripts/composites.py 2017-18
```

Sin `pip install -e .` (por ejemplo con Python 3.9, que el proyecto no admite): `PYTHONPATH=src python scripts/...`.
En macOS, `caffeinate -i` delante evita que la máquina entre en reposo a mitad de la descarga.

Cada bloque descarga unos 30–40 MB (solo la ventana del bloque, nunca la escena entera) y tarda de 3 a 8 minutos con
una conexión lenta; hasta cuatro tiles a la vez. Solo se guarda el compuesto, unos 7 MB por bloque.

Si se interrumpe, al volver a ejecutarlo salta los bloques que ya tienen archivo. Una lectura cortada se reintenta
hasta 5 veces; un bloque que sigue fallando se salta (sin dejar archivo) y los demás continúan: el resumen final dice
cuáles faltan y basta con volver a ejecutar el mismo comando. Una fecha cuyos archivos no se pueden leer se cambia por
la siguiente más limpia; si faltan fechas por errores de lectura, el bloque queda pendiente en vez de guardarse
incompleto.

## Qué hace con cada bloque

1. Busca las escenas del tile MGRS del bloque en la temporada, de modo que las bandas ya están en la cuadrícula del
   bloque y no hay que reproyectar.
2. Lee la capa SCL (20 m) solo en la ventana del bloque y elige las 4 fechas con más píxeles limpios. El porcentaje de
   nubes del catálogo se mide sobre la escena entera y engaña.
3. Lee las 6 bandas en la ventana del bloque: B02, B03, B04 y B08 a 10 m, y B11 y B12 a 20 m llevadas a 10 m con
   remuestreo bilineal.
4. Convierte a reflectancia con la escala y el desplazamiento de cada escena (desde enero de 2022 ESA suma 1000).
5. Enmascara sin dato (0), saturado (1), sombra de nube (3), nube (8 y 9) y cirro (10). El agua (6) se conserva.
6. Calcula la mediana por píxel y por banda de las fechas limpias, y cuenta cuántas tuvo cada píxel.

## Qué recibe la etapa siguiente

- `data/processed/composites/<temporada>/<bloque>.tif`: GeoTIFF en la misma cuadrícula de 10 m que las etiquetas del
  bloque (1024 × 1024 píxeles, UTM del tile), de modo que imagen y etiqueta coinciden píxel a píxel. 7 bandas en int16:
  `blue`, `green`, `red`, `nir`, `swir16`, `swir22` (reflectancia × 10 000; la escala 0,0001 va en el archivo) y
  `clear_dates` (número de fechas limpias del píxel). `-32768` es sin dato. Las fechas y escenas usadas van en las
  etiquetas del archivo (`dates`, `scenes`). Los índices (NDVI, MVI, NDMI…) no se guardan: se calculan al leer.
- `reports/tables/composites_qc.csv`: una fila por bloque y temporada con las escenas encontradas, las fechas usadas,
  el porcentaje limpio de cada una y la parte del bloque con 0, 1 o 2+ fechas limpias.

Los compuestos no van al repositorio (`data/processed/` está en `.gitignore`): se comparten como un zip que se
descomprime en la raíz del repo.

## Resultados

Las tres temporadas están completas: 147 compuestos (49 bloques × 3), unos 1,1 GB. Todos los bloques tienen 4 fechas.
Detalle por bloque en `reports/tables/composites_qc.csv`.

| Temporada | Escenas por bloque | Fecha elegida menos limpia | Peor bloque: píxeles sin fecha limpia | Peor bloque: píxeles con 2+ fechas |
|---|---|---|---|---|
| 2017-18 | 7–17 | 7 % del bloque | 7,1 % | 69,2 % |
| 2019-20 | 35–73 | 93 % | 0,02 % | 99,8 % |
| 2024-25 | 39–75 | 94 % | 0,3 % | 98,9 % |

2019-20 y 2024-25 salen casi sin huecos. Las fechas de 2019-20 caen sobre todo en noviembre-diciembre de 2019 y en abril
de 2020; las de 2024-25, en noviembre de 2024 y de enero a marzo de 2025.

### 2017-18: menos escenas, usar `clear_dates`

En 2017-18 el catálogo tiene muchas menos escenas (7 por bloque en el tile `17QQE`, 15–17 en los demás), así que a
veces hay que usar fechas con bastantes nubes; las nubes se enmascaran píxel a píxel, de modo que esas fechas solo
aportan donde está despejado. 41 de los 49 bloques tienen menos del 0,5 % de píxeles sin fecha limpia, pero cuatro
bloques de la región norte quedan peor:

| Bloque | Zona | Uso | Sin fecha limpia | Con una sola fecha |
|---|---|---|---|---|
| `17QPE_r02_c09` | Cayos de Santa María y Caguanes | train | 7,1 % | 17,2 % |
| `17QPE_r02_c08` | Cayos de Santa María y Caguanes | train | 4,4 % | 26,4 % |
| `17QQE_r00_c04` | Jardines del Rey | test | 2,3 % | 9,2 % |
| `17QQE_r03_c03` | Gran Humedal del Norte de Ciego de Ávila | train | 1,1 % | 12,3 % |

Un píxel sin fecha limpia no tiene dato. Uno con una sola fecha no tiene mediana que filtre las nubes que la SCL no
detecta, así que puede traer restos. Para la evolución (etapa 5) y la salud (etapa 6), que comparan años, conviene
descartar o marcar en 2017-18 los píxeles con `clear_dates` < 2 antes de comparar; si no, en estos bloques pueden
aparecer cambios falsos debidos a nubes, justo en la región afectada por el huracán Irma.
