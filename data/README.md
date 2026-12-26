# data/

- `raw/` – downloads kept as-is (GMW and WorldCover tiles). Also used by the proof of concept.
- `interim/` – proof-of-concept files (Zapata composite and labels).
- `processed/` – everything one stage hands to the next:
  - `blocks.csv` –  selected blocks with id, MGRS tile, CRS, bounds, zone and split
  - `labels/` –  `2020/<block>.tif`, `gmw_2018/`, `gmw_2020/`, `gmw_2025/`
  - `composites/` – `2017-18/<block>.tif`, `2019-20/`, `2024-25/`
  - `dem/` – `<block>.tif`, elevation (Copernicus DEM GLO-30) on the block grid, for the Random Forest
  - `patches/` – 256 x 256 patches and `splits.csv`
  - `rf_samples/` – pixels the Random Forest learns from and is tuned on: `train.npz`, `zones.npz`, `val.npz`
  - `predictions/` – stages 3 and 4: `<model>/<season>/<block>.tif`
  - `change/` – `<block>.tif`
  - `health/` – `indices/`, `classes/`
