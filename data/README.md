# data/

- `raw/` – downloads kept as-is (GMW, WorldCover, HGMF, geoBoundaries). Also used by the proof of concept.
- `interim/` – proof-of-concept files (Zapata composite and labels).
- `processed/` – everything one stage hands to the next:
  - `blocks.csv` – every block with mangrove in Cuba: id, MGRS tile, CRS, bounds, zone, split, core70, province
  - `labels/` – `votes_2020/<block>.tif`, `2020/`, `gmw_2018/`, `gmw_2020/`, `gmw_2025/` (see docs/labels.md)
  - `composites/` – `2017-18/<block>.tif`, `2019-20/`, `2024-25/`
  - `patches/` – 256 x 256 patches and `splits.csv`
  - `predictions/` – stages 3 and 4: `<model>/<season>/<block>.tif`
  - `change/` – `<block>.tif`
  - `health/` – `indices/`, `classes/`
