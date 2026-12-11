# Etiquetas

`scripts/labels.py` genera las etiquetas de manglar de 2020 sobre los bloques de 10 × 10 km de `mangrove.grid`,
y las capas de GMW v4.1 que usa la etapa de evolución.

## Fuentes

| Mapa | Qué aporta | Licencia |
|---|---|---|
| [GMW v4.0.19](https://zenodo.org/records/12756047), 2020 | Global Mangrove Watch, ráster de 0,0001° | CC BY 4.0 |
| [ESA WorldCover 2020 v100](https://esa-worldcover.org), clase 95 | Cobertura del suelo a 10 m | CC BY 4.0 |
| [HGMF 2020](https://doi.org/10.7910/DVN/PKAN93) (Jia et al., 2023) | Manglar global a 10 m, en polígonos | CC0 |
| [GMW v4.1.12](https://zenodo.org/records/21346457), 2018, 2020 y 2025 | Referencia para la etapa de evolución | CC BY 4.0 |
| [geoBoundaries](https://www.geoboundaries.org) CUB ADM0 y ADM1 | Contorno de Cuba y de sus provincias (OpenStreetMap) | ODbL 1.0 |

## Capas

Para cada bloque, en `data/processed/labels/`:

| Capa | Valores |
|---|---|
| `votes_2020/<bloque>.tif` | Qué mapas ven manglar, en bits: 1 GMW, 2 WorldCover, 4 HGMF (0 = ninguno, 7 = los tres) |
| `2020/<bloque>.tif` | 1 manglar (GMW y al menos otro mapa), 0 no manglar (ningún mapa), 255 ignorar (los mapas discrepan) |
| `gmw_2018/`, `gmw_2020/`, `gmw_2025/` | GMW v4.1: 1 manglar, 0 no manglar |

En todas las capas, 255 marca además los píxeles que no cuentan en el bloque:

- **Fuera de Cuba**: a más de 0,22° (~24 km) del contorno de geoBoundaries. Ese margen alcanza el manglar cubano más
  alejado del contorno (en Jardines de la Reina, a ~0,20°) y deja fuera Cayo Lobos (Bahamas, a 0,26°).
- **Contados en otro bloque**: los bloques de tiles vecinos se solapan en franjas de pocos km. Cada lugar cuenta en un
  solo bloque (`mangrove.grid.owned`): primero en uno de la zona UTM de su longitud, luego en el del tile cuyo cuadrado
  MGRS de 100 km lo contiene y, si aún empatan, en el de menor id.

Así, sumar una capa sobre todos los bloques da el área de Cuba sin contar nada dos veces. Las áreas son píxeles de
10 m en UTM (0,01 ha cada uno); la deformación de UTM en Cuba es menor del 0,2 %.

La etiqueta exige GMW, que es también la referencia de la etapa de evolución. La etiqueta de mayoría (dos o tres
mapas, sin exigir GMW) se obtiene de `votes_2020` y permite medir cuánto pesa esa decisión. Los tres mapas están bien
registrados entre sí: desplazar uno ±3 píxeles respecto a otro no mejora su IoU en más de 0,012.

## Bloques

Se usan los 705 bloques que tienen algún píxel de manglar en Cuba según cualquiera de los tres mapas, de los 2406 que
tocan Cuba con su margen. `core70` marca los 175 de más manglar según GMW, que juntos tienen el 70 %, por si una etapa
necesita menos datos (por ejemplo, para descargar compuestos de tres temporadas).

## Zonas y para qué se usa cada una

Las 15 zonas están en `ZONES`, en `scripts/labels.py`. Los bloques que quedan fuera de todas van a la más cercana.

| Región | Zonas |
|---|---|
| Prueba (`test`) | Sur de Pinar del Río · Norte de Villa Clara y Sancti Spíritus · Golfo de Guacanayabo y delta del Cauto |
| Validación (`val`) | Isla de la Juventud y cayos de los Canarreos · Norte de Camagüey y Las Tunas |
| Entrenamiento (`train`) | Las otras 10 zonas |
| `buffer` | Bloques de prueba o validación que tocan uno de entrenamiento; no se usan |

| Región | Bloques | Manglar de la etiqueta |
|---|---|---|
| `train` | 455 | 62,8 % |
| `val` | 123 | 14,3 % |
| `test` | 93 | 19,1 % |
| `buffer` | 34 | 3,9 % |

## Concordancia entre los mapas

| Manglar en Cuba, 2020 | ha |
|---|---|
| GMW | 401.136 |
| WorldCover | 488.036 |
| HGMF | 369.610 |
| Al menos un mapa | 542.179 |
| Etiqueta: GMW y al menos otro mapa | 390.994 |
| Dos o tres mapas (mayoría) | 413.631 |
| Los tres mapas | 302.972 |

El 72 % del manglar de algún mapa tiene etiqueta 1; el resto se ignora al entrenar. Ese porcentaje va del 83 % en
Guanahacabibes al 60 % en la Ciénaga de Zapata, donde HGMF ve bastante más manglar que GMW. La intersección sobre
unión es 0,75 entre GMW y WorldCover, 0,69 entre GMW y HGMF y 0,61 entre WorldCover y HGMF.

GMW v4.1 da 396.780 ha en 2018, 396.288 en 2020 y 391.487 en 2025. Para 2020 queda un 1,2 % por debajo de GMW v4.0.19,
porque es otra versión del producto.

Las tablas por combinación de mapas, por provincia y por zona están en `reports/tables/labels_by_*.csv` y se ven en
`notebooks/02_labels.ipynb`.

## Cómo ejecutarlo

Desde la raíz del repositorio. En Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/labels.py
```

En macOS o Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/labels.py
```

Descarga ~1,3 GB, todo gratuito y sin cuenta (Zenodo, AWS, Harvard Dataverse y GitHub), y ocupa ~3,2 GB en
`data/raw/` porque los vectores de GMW v4.1 se descomprimen. Usa hasta 8 procesos. Si se interrumpe, al volver a
ejecutarlo continúa donde iba.

## Qué recibe la etapa siguiente

- `data/processed/blocks.csv`: un bloque por fila, con `tile`, `epsg`, `left`, `top` (esquina superior izquierda en
  UTM), centro (`lon`, `lat`), `zone`, `split`, `core70`, `province` y hectáreas de GMW, de algún mapa y de la
  etiqueta.
- `data/processed/labels/`: las capas de arriba.
- `mangrove.grid`: `Block`, `blocks_for()`, `owned()` y `read_on_block()` para leer cualquier ráster en un bloque.
