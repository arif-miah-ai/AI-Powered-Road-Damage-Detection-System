"""Single source of model and API configuration."""
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("ROADVISION_MODEL_PATH", str(ROOT / "models/best.pt")))
CLASSES = json.loads((ROOT / "configs/classes.json").read_text())["names"]
MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
IMAGE_SIZE = 640
DEVICE = os.getenv("ROADVISION_DEVICE", "cpu")
API_KEY = os.getenv("ROADVISION_API_KEY", "")

MODEL_METADATA = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
MODEL_NAME = MODEL_METADATA["model"]
MODEL_VERSION = MODEL_METADATA["version"]
