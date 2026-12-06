"""All locations (pathlib). Data lives under data/ (gitignored except meta). Env overrides: RS_DATA, RS_WAV, RS_RAW, RS_CACHE, RS_META, RS_OUT."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RS_DATA", ROOT / "data"))
META = Path(os.environ.get("RS_META", DATA / "meta.csv"))
CLIPS = Path(os.environ.get("RS_WAV", DATA / "clips"))
RAW = Path(os.environ.get("RS_RAW", DATA / "raw"))
CACHE = Path(os.environ.get("RS_CACHE", DATA / "cache"))
OUT = Path(os.environ.get("RS_OUT", ROOT / "outputs"))
EVAL = OUT
MODELS = OUT / "models"
