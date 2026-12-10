# Etiquetas

## Zonas y para qué se usa cada una

Se usan las 15 zonas de `docs/lineas-de-trabajo` (coordenadas en `ZONES`, en `scripts/labels.py`).
Dentro de ellas, los bloques de 10 × 10 km con más manglar según GMW 2020, hasta sumar el 70 % del de Cuba.

| Región | Zonas |
|---|---|
| Prueba (`test`) | Sur de Pinar del Río · Norte de Villa Clara y Sancti Spíritus · Golfo de Guacanayabo y delta del Cauto |
| Validación (`val`) | Isla de la Juventud y cayos de los Canarreos · Norte de Camagüey y Las Tunas |
| Entrenamiento (`train`) | Las otras 10 zonas |
| `buffer` | Bloques de prueba o validación que tocan uno de entrenamiento; no se usan |

Resultado: 178 bloques (112 de entrenamiento, 25 de validación, 37 de prueba y 4 de buffer), 18.665 km².

## Cómo ejecutarlo

Desde la raíz del repositorio:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/labels.py
```

Descarga ~0,75 GB, todo gratuito y sin cuenta (Zenodo y AWS), y ocupa ~2,7 GB en `data/raw/` porque los
vectores de GMW v4.1 se descomprimen. Si se interrumpe, al volver a ejecutarlo continúa donde iba. Los resultados se ven en `notebooks/02_labels.ipynb`.

## Qué recibe la etapa siguiente

- `data/processed/blocks.csv`: bloques a descargar, con `tile`, `epsg`, `left`, `top` (esquina superior
  izquierda en UTM), zona y región (`split`).
- `data/processed/labels/2020/<bloque>.tif`: 0 no manglar, 1 manglar, 2 solo GMW, 3 solo WorldCover
  (2 y 3 se ignoran al entrenar).
- `data/processed/labels/gmw_2018/`, `gmw_2020/`, `gmw_2025/`: GMW v4.1, 0/1, referencia para la evolución.
- `mangrove.grid`: `Block`, `blocks_for()` y `read_on_block()` para leer cualquier ráster en un bloque.
