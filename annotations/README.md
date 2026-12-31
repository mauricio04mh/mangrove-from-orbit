# annotations/

Hand-labelled points.

- `validation/points.csv`, `validation/design.csv`: the stratified random sample of reference points for detection
  and change, drawn by `scripts/validation_sample.py` (design.csv holds the strata and the maps' values: labellers
  must not look at it)
- `validation/labels/<name>.csv`: each labeller's blind labels of those points in the three seasons, made with
  `scripts/validation_app.py`; two labellers on the same points give the double labels (see `docs/validation.md`)
- `health_check_points.csv` – points used to check the health classes
