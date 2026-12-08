"""Data Health Score (0-100) + column-level diagnostics.

Sub-scores
  completeness : 1 - missing cells / all cells                (NaN *and* null-like tokens such as 'N/A')
  uniqueness   : 1 - duplicate rows / rows                    (exact + near duplicates, see transforms.duplicate_mask)
  validity     : 1 - invalid cells / checked cells            (numeric, dirty-numeric and date columns only)
                 invalid = unparseable garbage | numbers stored with symbols/commas | unparseable dates
                           | extreme outliers (Tukey 3xIQR fences)
  consistency  : 1 - inconsistent cells / checked cells       (date columns: non-dominant date format;
                 text columns: spelling that differs from its group's canonical variant by case/whitespace only)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from wrangler import transforms as T


@dataclass
class HealthReport:
    overall: float
    completeness: float
    uniqueness: float
    validity: float
    consistency: float
    grade: str
    details: dict = field(default_factory=dict)

    def subscores(self) -> dict:
        return {"Completeness": self.completeness, "Uniqueness": self.uniqueness,
                "Validity": self.validity, "Consistency": self.consistency}


def _grade(score: float) -> str:
    return next(g for floor, g in config.GRADE_BANDS if score >= floor)


def _pct(bad: float, total: float) -> float:
    return 100.0 if total <= 0 else float(np.clip(100.0 * (1 - bad / total), 0, 100))


def _classify(df: pd.DataFrame) -> dict:
    """column -> 'dirty_numeric' | 'numeric' | 'date' | 'text' | 'other'"""
    kinds, numeric_cols = {}, set(df.select_dtypes(include="number").columns)
    for c in df.columns:
        s = df[c]
        if c in numeric_cols:
            kinds[c] = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(s):
            kinds[c] = "date"
        elif T.is_text_series(s):
            kinds[c] = ("dirty_numeric" if T.suspected_dirty_numeric(s) else
                        "date" if T.suspected_date(s) else "text")
        else:
            kinds[c] = "other"
    return kinds


def _extreme_mask(x: pd.Series) -> pd.Series:
    nn = x.dropna()
    if len(nn) < 8:
        return pd.Series(False, index=x.index)
    q1, q3 = nn.quantile(0.25), nn.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series(False, index=x.index)
    k = config.EXTREME_IQR_K
    return ((x < q1 - k * iqr) | (x > q3 + k * iqr)).fillna(False)


def compute_health(df: pd.DataFrame) -> HealthReport:
    T.assert_unique_columns(df)
    n, m = df.shape
    if n == 0 or m == 0:                                     # same keys as the normal path so callers never KeyError
        return HealthReport(0, 0, 0, 0, 0, "F", {
            "rows": n, "columns": m, "missing_cells": 0, "missing_pct": 0.0, "duplicate_rows": 0, "exact_duplicates": 0,
            "near_duplicates": 0, "duplicate_pct": 0.0, "invalid_cells": 0, "invalid_by_column": {},
            "inconsistent_cells": 0, "inconsistent_by_column": {}, "column_kinds": {}})
    kinds = _classify(df)
    miss = pd.DataFrame({c: T.missing_mask(df[c]) for c in df.columns})
    missing_cells = int(miss.to_numpy().sum())

    dup_norm = int(T.duplicate_mask(df, normalize=True).sum())
    dup_exact = int(df.duplicated().sum())

    # ---- validity
    invalid = checked = 0
    invalid_by_col = {}
    for c, kind in kinds.items():
        present = ~miss[c]
        if kind == "numeric":
            x = df[c].astype(float)
            bad = _extreme_mask(x) & present
        elif kind == "dirty_numeric":
            parsed = T.to_numeric_clean(df[c])
            unparseable = present & parsed.isna()
            needs_cleaning = present & parsed.notna()                  # stored as text => format-invalid
            bad = unparseable | needs_cleaning
        elif kind == "date":
            parsed = T.parse_dates(df[c])
            bad = present & parsed.isna()
        else:
            continue
        checked += int(present.sum())
        invalid += int(bad.sum())
        if bad.any():
            invalid_by_col[c] = int(bad.sum())
    # dirty-numeric columns also hide extreme outliers once parsed
    for c in [c for c, k in kinds.items() if k == "dirty_numeric"]:
        extra = _extreme_mask(T.to_numeric_clean(df[c])) & ~miss[c]
        invalid += int(extra.sum())
        invalid_by_col[c] = invalid_by_col.get(c, 0) + int(extra.sum())

    # ---- consistency
    incons = ccheck = 0
    incons_by_col = {}
    for c, kind in kinds.items():
        present = ~miss[c]
        if kind == "date" and T.is_text_series(df[c]):
            sig = df[c][present].map(T.date_signature)
            if len(sig):
                bad = int((sig != sig.mode().iloc[0]).sum())
                incons += bad; ccheck += len(sig)
                if bad: incons_by_col[c] = bad
        elif kind == "text":
            vals = df[c][present].astype("string")
            if vals.empty or vals.nunique() / len(vals) > 0.95:        # IDs / free text are not categorical
                continue
            key = vals.str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
            canonical = vals.groupby(key).agg(lambda v: v.mode().iloc[0])
            bad = int((vals != key.map(canonical)).sum())
            incons += bad; ccheck += len(vals)
            if bad: incons_by_col[c] = bad

    comp = _pct(missing_cells, n * m)
    uniq = _pct(dup_norm, n)
    vali = _pct(invalid, checked)
    cons = _pct(incons, ccheck)
    w = config.HEALTH_WEIGHTS
    overall = w["completeness"] * comp + w["uniqueness"] * uniq + w["validity"] * vali + w["consistency"] * cons
    return HealthReport(
        overall=round(overall, 1), completeness=round(comp, 1), uniqueness=round(uniq, 1),
        validity=round(vali, 1), consistency=round(cons, 1), grade=_grade(overall),
        details={"rows": n, "columns": m, "missing_cells": missing_cells,
                 "missing_pct": round(100 * missing_cells / (n * m), 2),
                 "duplicate_rows": dup_norm, "exact_duplicates": dup_exact,
                 "near_duplicates": max(dup_norm - dup_exact, 0),
                 "duplicate_pct": round(100 * dup_norm / n, 2),
                 "invalid_cells": invalid, "invalid_by_column": invalid_by_col,
                 "inconsistent_cells": incons, "inconsistent_by_column": incons_by_col,
                 "column_kinds": kinds})


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, missing, unique, skewness, zeros, suspected dirty-numeric / date flags."""
    T.assert_unique_columns(df)
    kinds = _classify(df)
    rows = []
    for c in df.columns:
        s, kind = df[c], kinds[c]
        miss = int(T.missing_mask(s).sum())
        numeric = None
        if kind == "numeric":
            numeric = s.astype(float)
        elif kind == "dirty_numeric":
            numeric = T.to_numeric_clean(s)
        skew = float(numeric.skew()) if numeric is not None and numeric.notna().sum() > 2 else np.nan
        note = ""
        if kind == "dirty_numeric":
            raw = s[~T.missing_mask(s)].astype(str)
            note = "numbers stored as text, e.g. " + ", ".join(repr(v) for v in raw.head(2))
        elif kind == "date" and T.is_text_series(s):
            sigs = s[~T.missing_mask(s)].map(T.date_signature).nunique()
            note = f"{sigs} different date format(s)" if sigs > 1 else "dates stored as text"
        rows.append({"column": c, "dtype": str(s.dtype), "missing": miss,
                     "missing_pct": round(100 * miss / max(len(df), 1), 2),
                     "unique": int(s[~T.missing_mask(s)].nunique()), "skewness": round(skew, 3) if not np.isnan(skew) else np.nan,
                     "zeros": int((numeric == 0).sum()) if numeric is not None else 0,
                     "suspected_dirty_numeric": kind == "dirty_numeric", "suspected_date": kind == "date",
                     "notes": note})
    return pd.DataFrame(rows)
