"""Local spectral moments for gas adsorption and diffusion in MOFs."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("LSM_WORK", ROOT / "work")).resolve()
DATA = WORK / "data"
MODELS = DATA / "models"
GEOMETRY = DATA / "geometry"
REFERENCE = ROOT / "reference"
PREDICTIONS = WORK / "refits"
OUTPUT = WORK / "results"
TASKS = ("HN", "HO", "UN", "UO", "DN", "DO", "IN", "IO")
PRIMARY = ("erph", "lsm")
VARIANTS = ("first", "gap", "meanmax", "mediqr", "coarse", "cut8", "cut10", "cut12")
