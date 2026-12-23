"""Project paths and the registered experiment settings."""

from __future__ import annotations

import os
from pathlib import Path

from .io import read_json

ROOT = Path(os.environ.get("OILPALM_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
MASKS = DATA / "masks"
GRIDS = DATA / "processed" / "grids"
POINTS = DATA / "processed" / "confirmation"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
ONNX_MODEL = ROOT / "web" / "public" / "models" / "sawit-sumatra.onnx"

BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
NATIVE_10M_BANDS = ("B2", "B3", "B4", "B8")
RESAMPLED_BANDS = tuple(b for b in BANDS if b not in NATIVE_10M_BANDS)
FOUR_BAND_INDEX = tuple(BANDS.index(b) for b in NATIVE_10M_BANDS)
CONDITIONS = ("four_bands", "ten_bands")

PATCH_SIZE = 128
IGNORE = 255
THRESHOLD = 0.5
NODATA = -9999


def load_experiment(path: Path | None = None) -> dict:
    """Return folds, seeds and hyperparameters of the registered experiment."""
    return read_json(path or ROOT / "configs" / "experiment.json")
