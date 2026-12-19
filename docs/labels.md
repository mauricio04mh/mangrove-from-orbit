# Etiquetas

## Regiones, zonas y para qué se usa cada una

Dos regiones de estudio completas: la Ciénaga de Zapata y la costa norte de Sancti Spíritus y Ciego de Ávila
(coordenadas en `REGIONS` y `ZONES`, en `scripts/labels.py`). En cada una se toman los bloques de 10 × 10 km con más
manglar según GMW 2020, hasta sumar el 90 % del de la región.

| Región | Zona | Uso |
|---|---|---|
| Ciénaga de Zapata | Costa sur y bahía de Cochinos | Prueba (`test`) |
| | Oeste de la península | Validación (`val`) |
| | Ensenada de la Broa y centro de la Ciénaga | Entrenamiento (`train`) |
| Norte de Sancti Spíritus y Ciego de Ávila | Cayos de Santa María y Caguanes | Entrenamiento |
| | Jardines del Rey | Prueba |
| | Gran Humedal del Norte de Ciego de Ávila | Entrenamiento |
| `buffer` | Bloques de prueba o validación a menos de 10,5 km de uno de entrenamiento | No se usan |

Resultado: 49 bloques (26 de entrenamiento, 8 de validación, 13 de prueba y 2 de buffer), 5.138 km², con el 91,1 % de
las 78.302 ha de manglar de las dos regiones.

## Cómo ejecutarlo

Desde la raíz del repositorio:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/labels.py
```

Descarga ~0,6 GB, todo gratuito y sin cuenta (Zenodo y AWS); casi todo son los vectores mundiales de GMW v4.1, que
ocupan ~2,5 GB en `data/raw/` una vez descomprimidos. Si se interrumpe, al volver a ejecutarlo continúa donde iba. Los
resultados se ven en `notebooks/02_labels.ipynb`.

## Qué recibe la etapa siguiente

- `data/processed/blocks.csv`: bloques a descargar, con `tile`, `epsg`, `left`, `top` (esquina superior
  izquierda en UTM), región (`region`), zona y uso (`split`).
- `data/processed/labels/2020/<bloque>.tif`: 0 no manglar, 1 manglar, 2 solo GMW, 3 solo WorldCover
  (2 y 3 se ignoran al entrenar).
- `data/processed/labels/gmw_2018/`, `gmw_2020/`, `gmw_2025/`: GMW v4.1, 0/1, referencia para la evolución. En los
  cayos del norte marca bastante menos manglar que GMW v4.0.19 (−23 % a −33 % en 2020), así que conviene comparar
  tendencias y no áreas absolutas.
- `mangrove.grid`: `Block`, `blocks_for()` y `read_on_block()` para leer cualquier ráster en un bloque.
