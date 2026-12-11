# data/

- `raw/` – downloads kept as-is (GMW, WorldCover, HGMF, geoBoundaries). Also used by the proof of concept.
  `raw_manifest.csv` lists the size and SHA-256 of each file, and `remote_manifest.csv` the size and ETag of the ESA
  WorldCover composites, which are read from AWS without downloading them: `python scripts/manifest.py --check` tells
  whether yours are the same.
- `interim/` – proof-of-concept files (Zapata composite and labels).
- `processed/` – everything one stage hands to the next:
  - `blocks.csv` – every block with mangrove in Cuba: id, MGRS tile, CRS, bounds, zone, split, core70, province
  - `labels/` – `votes_2020/<block>.tif`, `2020/`, `gmw_2018/`, `gmw_2020/`, `gmw_2025/` (see docs/labels.md)
  - `composites/` – model inputs of the core70 and test blocks (every block with `--all`): `esa_2020/<block>.tif`, the
    12 bands of 2020 from the ESA WorldCover composites (see docs/dataset-card.md); later our own seasons, `2017-18/`,
    `2019-20/`, `2024-25/`
  - `patches/` – `patches.csv`: the 256 x 256 patches of the blocks with inputs, with their split and type. No pixels
    are copied: `mangrove.dataset.read_patch()` reads a patch from the composite and the labels
  - `predictions/` – stages 3 and 4: `<model>/<season>/<block>.tif`
  - `change/` – `<block>.tif`
  - `health/` – `indices/`, `classes/`
