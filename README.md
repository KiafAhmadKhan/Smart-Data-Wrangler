# 🧹 Smart Data Wrangler — AI Data Cleaning & Auto-EDA Copilot

Upload a messy CSV/Excel file and get a **data-health score**, **Isolation-Forest outlier detection with plain-English
explanations**, a **point-and-click, reversible cleaning pipeline**, a **downloadable standalone `clean_pipeline.py`** that
reproduces every step, and a **Gemini-powered copilot** (cleaning plan, executive insights, data Q&A) that falls back to a
deterministic rule-based advisor when no API key is available — so every feature works offline.

<img width="1744" height="723" alt="image" src="https://github.com/user-attachments/assets/e69c8e3c-9065-4502-9c0d-f9d230fe28a8" />

<img width="1776" height="763" alt="image" src="https://github.com/user-attachments/assets/4b303c4e-038b-4b32-a8b2-d64fe2dc6236" />

<img width="1735" height="804" alt="image" src="https://github.com/user-attachments/assets/639aea50-b6b2-455c-975e-9cf3ebc21c65" />




## Highlights
| | |
|---|---|
| **Health score 0-100** | Completeness · Uniqueness (exact + near duplicates) · Validity · Consistency, with per-column diagnostics |
| **Isolation Forest lab** | `SimpleImputer(median) → StandardScaler → IsolationForest`; contamination 1–20 %; per-row "why flagged" (top features, σ, % of deviation); warns about extremes the forest missed |
| **Reversible wrangler** | duplicates (incl. near-dups) · dirty numerics (`₹12,500`, `N/A`) · date standardisation · missing-value imputation · outlier removal / IQR winsorising · snake_case — with Undo / Reset |
| **Code export** | the exact functions the app ran are embedded verbatim in the script → output is identical (verified by tests) |
| **Gemini copilot** | `google-genai` + `gemini-2.5-flash`, grounded on a *statistical profile only* (no raw rows, PII columns withheld, questions redacted) |
| **Offline fallback** | rule-based advisor if the key is missing, the SDK is absent, or the API call fails |

## Architecture
```
                        ┌──────────────────────────── app.py (Streamlit, 4 tabs) ───────────────────────────┐
 CSV / XLSX ──► wrangler/loader.py                                                                           │
 (or sample)        │  raw values preserved ('N/A', '₹12,500')                                               │
                    ▼                                                                                        │
   ┌────────── profiler/health_check.py ──────────┐   ┌────── ml_engine/outlier_detector.py ──────┐        │
   │ HealthReport (4 sub-scores) + column profile │   │ Imputer → Scaler → IsolationForest        │        │
   └──────────────────────┬───────────────────────┘   │ labels(-1/1) · scores(0-1) · explanations │        │
                          │                           └──────────────────┬────────────────────────┘        │
                          ▼                                              ▼                                 │
                 wrangler/transforms.py  ◄── pure functions shared by everything ──► eda/visualizer.py     │
                          ▲                                              (Plotly: health, scatter,         │
                          │ history of (step, params)                     before/after, heatmap)           │
                 wrangler/cleaner.py ──► generate_python_script() ──► clean_pipeline.py (standalone)       │
                          │                                                                                │
                          ▼ statistical profile only (no raw rows / PII)                                   │
              ai_copilot/gemini_advisor.py ──► Gemini 2.5 Flash  ──(no key / error)──► offline advisor     │
                                                                                                           │
                          └──────────────────────────────────────────────────────────────────────────────────┘
```

## Folder structure
```
smart_data_wrangler/
├── app.py                      # Streamlit UI (4 tabs, custom CSS)
├── config.py                   # contamination limits, health weights, GEMINI_API_KEY loader
├── data/
│   ├── sample_dirty_sales.csv  # 150-row messy retail dataset (+ generate_sample_dirty_sales.py)
├── profiler/health_check.py    # health score + column diagnostics
├── ml_engine/outlier_detector.py
├── wrangler/{transforms,cleaner,loader}.py
├── eda/visualizer.py
├── ai_copilot/gemini_advisor.py
├── tests/test_wrangler.py      # 83 unittest cases
├── qa/                         # QA runner: tests · benchmark · coverage · mutation → QA_REPORT.md
└── QA_REPORT.md
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.10+
pip install -r requirements.txt                          # pandas must be >=2.1,<3.0
streamlit run app.py
```
Click **Load Sample Dirty Dataset** in the sidebar (or upload your own `.csv` / `.xlsx`).
To enable Gemini, paste a key in the sidebar *or* `export GEMINI_API_KEY=...`. Without a key the offline advisor is used.

## Tests & QA
```bash
python -m unittest discover -s tests -v        # 83 tests (no API key, no network needed)
python -m qa.run_qa tests|benchmark|coverage|mutation|report
```
See **QA_REPORT.md** for pass rates, Isolation-Forest benchmarks (including its blind spots), coverage, mutation testing and
the list of accepted trade-offs.
