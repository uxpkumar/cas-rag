import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("CASRAG_DATA", ROOT / "data"))
CORPUS = DATA / "corpus"
RESULTS = Path(os.environ.get("CASRAG_RESULTS", ROOT / "results"))
