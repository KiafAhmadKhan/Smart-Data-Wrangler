"""Central configuration for Smart Data Wrangler."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAMPLE_DATASET_PATH = ROOT / "data" / "sample_dirty_sales.csv"

# ---------------------------------------------------------------- Isolation Forest
DEFAULT_CONTAMINATION = 0.05
MIN_CONTAMINATION, MAX_CONTAMINATION = 0.01, 0.20
IFOREST_N_ESTIMATORS = 200
RANDOM_STATE = 42
MIN_ROWS_FOR_OUTLIERS = 10

# ---------------------------------------------------------------- Health score (weights must sum to 1.0)
HEALTH_WEIGHTS = {"completeness": 0.35, "uniqueness": 0.20, "validity": 0.25, "consistency": 0.20}
EXTREME_IQR_K = 3.0            # Tukey "far out" fence used by the *validity* sub-score
GRADE_BANDS = ((90, "A"), (80, "B"), (65, "C"), (50, "D"), (0, "F"))

# ---------------------------------------------------------------- Generative AI
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_TEMPERATURE = 0.2
MAX_PROMPT_COLUMNS = 40


def get_api_key(override: str | None = None) -> str | None:
    """Priority: key typed in the Streamlit sidebar > GEMINI_API_KEY environment variable."""
    key = (override or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    return key or None
