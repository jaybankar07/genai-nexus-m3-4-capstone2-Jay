import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA_DIR))

import backend  # noqa: E402

__all__ = ["DATA_DIR", "backend"]
