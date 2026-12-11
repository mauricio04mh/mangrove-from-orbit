# annotations/

Hand-labelled points (see docs/validation.md).

- `validation_points.csv` – the stratified sample of 2020 mangrove: id, position, region and stratum of each point.
  It tells what the maps say, so labellers must not open it
- `validation_strata.csv` – pixels, area, assumed share of mangrove and points of each stratum
- `validation_points.kml` – the points with their 10 m pixel and 3 x 3 window, in a folder per labeller
- `labels/labeller_<k>.csv` – the sheet of each labeller; `labels/adjudication.csv` – the cover decided where
  labellers disagree
- `health_check_points.csv` – points used to check the health classes (to come)

Points to validate change (2018-2025) will come with the change stage: change is rare and needs strata of its own.
