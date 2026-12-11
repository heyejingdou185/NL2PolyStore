"""Shared settings. OPENAI_API_KEY and OPENAI_MODEL are read from the environment or .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
DUCKDB_PATH = DATA_DIR / "shop.duckdb"
RESULTS_DIR = ROOT / "results"

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = "shop"

# NL2PolyStore setting: one DuckDB table + one MongoDB collection
POLY_DUCKDB_PATH = DATA_DIR / "polystore.duckdb"
POLY_MONGO_DB = "polystore"

# same model for both paths so their results are comparable
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")


def require_openai_key():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Put it in .env (see .env.example) or export it.")
