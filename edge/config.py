"""Shared paths and constants for the edge server."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("RD_DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "app.db"
THUMB_DIR = DATA_DIR / "thumbs"
MODEL_DIR = DATA_DIR / "models"
CERT_DIR = DATA_DIR / "certs"
STATIC_DIR = ROOT / "static"

PORT = int(os.environ.get("RD_PORT", "8443"))

# Quality model (runs on the phone). Must match static/quality.js.
QUALITY_LABELS = ["good", "blurry", "cut_off", "no_receipt"]
QUALITY_FEATURE_VERSION = "qf1"
QUALITY_N_FEATURES = 13

# Field model (trained and run on the edge server).
FIELD_LABELS = ["store", "date", "item", "total", "payment", "other"]

# Below this confidence a prediction is flagged "needs review".
REVIEW_THRESHOLD = 0.6

for d in (DATA_DIR, THUMB_DIR, MODEL_DIR, CERT_DIR):
    d.mkdir(parents=True, exist_ok=True)
