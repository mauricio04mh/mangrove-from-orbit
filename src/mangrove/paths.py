"""Single source of truth for every input and output path used by the stages."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"  # downloads kept as-is
INTERIM = ROOT / "data" / "interim"  # proof of concept;
PROCESSED = ROOT / "data" / "processed"  # what one stage hands to the next

BLOCKS_CSV = PROCESSED / "blocks.csv"
LABELS = PROCESSED / "labels"
COMPOSITES = PROCESSED / "composites"
DEM = PROCESSED / "dem"
PATCHES = PROCESSED / "patches"
RF_SAMPLES = PROCESSED / "rf_samples"
PREDICTIONS = PROCESSED / "predictions"
CHANGE = PROCESSED / "change"
HEALTH = PROCESSED / "health"

MODELS = ROOT / "models"
ANNOTATIONS = ROOT / "annotations"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"


def label_path(layer, block_id):
    """Label raster of one block; layer is "2020", "gmw_2018", "gmw_2020" or "gmw_2025"."""
    return LABELS / layer / f"{block_id}.tif"


def composite_path(season, block_id):
    """Composite of one block for a dry season: "2017-18", "2019-20" or "2024-25"."""
    return COMPOSITES / season / f"{block_id}.tif"


def prediction_path(model, season, block_id):
    """Map of one block made by a model ("rf", "unet") from the composite of a season."""
    return PREDICTIONS / model / season / f"{block_id}.tif"


def dem_path(block_id):
    """Elevation of one block (Copernicus DEM GLO-30, scripts/dem.py)."""
    return DEM / f"{block_id}.tif"
