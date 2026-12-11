"""Single source of truth for every input and output path used by the stages."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"  # downloads kept as-is
INTERIM = ROOT / "data" / "interim"  # proof of concept;
PROCESSED = ROOT / "data" / "processed"  # what one stage hands to the next

BLOCKS_CSV = PROCESSED / "blocks.csv"
LABELS = PROCESSED / "labels"
COMPOSITES = PROCESSED / "composites"
PATCHES = PROCESSED / "patches"
PREDICTIONS = PROCESSED / "predictions"
CHANGE = PROCESSED / "change"
HEALTH = PROCESSED / "health"

MODELS = ROOT / "models"
ANNOTATIONS = ROOT / "annotations"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"


def label_path(layer, block_id):
    """Label raster of one block; layer is "votes_2020", "2020", "gmw_2018", "gmw_2020" or "gmw_2025"."""
    return LABELS / layer / f"{block_id}.tif"


def composite_path(season, block_id):
    """Model inputs of one block; season is "esa_2020" (ESA WorldCover composites) or one of ours."""
    return COMPOSITES / season / f"{block_id}.tif"
