"""Paths and tunable settings. Everything can be overridden with environment variables."""
import os
from pathlib import Path

try:  # load .env before any setting below is read
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "data" / "docs"))
ORDERS_PATH = Path(os.getenv("ORDERS_PATH", ROOT / "data" / "orders.json"))
TICKETS_PATH = Path(os.getenv("TICKETS_PATH", ROOT / "data" / "tickets.jsonl"))

CHUNKING = os.getenv("CHUNKING", "section")  # whole | fixed | section
TOP_K = int(os.getenv("TOP_K", "4"))
# Minimum share of (idf-weighted) question terms that must appear in the best chunk.
# Calibrated on the dev split by evaluation/retrieval_eval.py.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.15"))
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "4"))
MAX_QUESTION_CHARS = 1500
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
