"""Folders shared by the three studies. Scripts are run from this folder: python -m srtio3.train ..."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT / "external"      # official repositories, weights and experimental images (see README)
DATA = ROOT / "data"              # generated images, checkpoints, restored images
RESULTS = ROOT / "results"        # measurements
FIGURES = ROOT / "figures"
