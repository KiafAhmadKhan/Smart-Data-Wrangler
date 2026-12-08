"""Step-by-step, reversible cleaning engine + reproducible Python-script generator.

`DataCleaner` never re-implements logic: each method calls a pure function from `transforms.py` and records
(function name, parameters). `generate_python_script()` replays that history by embedding the *source code* of
exactly those functions, so the exported script is equivalent to what the app did.
"""
from __future__ import annotations

import inspect
import textwrap
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

import config
from wrangler import transforms as T


@dataclass
class StepRecord:
    func_name: str
    label: str
    params: dict
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    missing_before: int
    missing_after: int
    snapshot: pd.DataFrame = field(repr=False, default=None)     # state BEFORE the step (enables undo)


@dataclass
class CleaningConfig:
    """What the UI checkboxes/selectors produce. Steps run in a fixed, safe order."""
    standardize_names: bool = True
    parse_numeric: bool = True
    standardize_dates: bool = True
    standardize_text: bool = True
    remove_duplicates: bool = True
    impute_strategy: str | None = "median"           # median | mean | mode | drop_rows | None
    outlier_method: str | None = None                # remove_outliers | cap_iqr_winsorize | None
    contamination: float = config.DEFAULT_CONTAMINATION


# helpers every generated script needs / extra helpers only when an outlier step is used
_CORE_HELPERS = (T.is_text_series, T._to_float, T.null_token_mask, T.missing_mask, T.to_numeric_clean,
                 T.suspected_dirty_numeric, T.suspected_date, T.parse_dates, T.to_snake_case, T._text_key,
                 T.duplicate_mask)
_IFOREST_HELPERS = (T._is_id_like, T.numeric_feature_frame, T.build_iforest_pipeline, T.iforest_flags)
_STEP_FUNCS = {f.__name__: f for f in (
    T.step_standardize_column_names, T.step_parse_dirty_numeric, T.step_standardize_dates, T.step_standardize_text,
    T.step_remove_duplicates, T.step_impute_missing, T.step_handle_outliers)}


class DataCleaner:
    def __init__(self, df: pd.DataFrame, source_name: str = "input.csv"):
        T.assert_unique_columns(df)
        self.original = df.copy()
        self.df = df.copy()
        self.source_name = source_name
        self.history: list[StepRecord] = []

    # ------------------------------------------------------------------ core
    def _apply(self, fn, label: str, **params) -> "DataCleaner":
        before = self.df
        after = fn(before, **params)
        self.history.append(StepRecord(fn.__name__, label, params, len(before), len(after), before.shape[1],
                                       after.shape[1], int(before.isna().sum().sum()), int(after.isna().sum().sum()),
                                       snapshot=before))
        self.df = after
        return self

    # ------------------------------------------------------------------ steps
    def standardize_column_names(self):
        return self._apply(T.step_standardize_column_names, "Standardize column names (snake_case)")

    def parse_dirty_numeric(self, columns=None):
        return self._apply(T.step_parse_dirty_numeric, "Parse dirty numeric strings", columns=columns)

    def standardize_dates(self, columns=None):
        return self._apply(T.step_standardize_dates, "Standardize date columns", columns=columns)

    def standardize_text(self, columns=None):
        return self._apply(T.step_standardize_text, "Standardize text (whitespace / case variants)", columns=columns)

    def remove_duplicates(self, subset=None, normalize: bool = True):
        return self._apply(T.step_remove_duplicates, "Remove duplicate rows (exact + near)",
                           subset=subset, normalize=normalize, keep="first")

    def impute_missing(self, strategy: str = "median", columns=None):
        return self._apply(T.step_impute_missing, f"Handle missing values ({strategy})", strategy=strategy, columns=columns)

    def handle_outliers(self, method: str = "remove_outliers", contamination: float = config.DEFAULT_CONTAMINATION):
        if not config.MIN_CONTAMINATION <= contamination <= config.MAX_CONTAMINATION:
            raise ValueError(f"contamination must be within [{config.MIN_CONTAMINATION}, {config.MAX_CONTAMINATION}]")
        return self._apply(T.step_handle_outliers, f"Handle Isolation Forest outliers ({method})", method=method,
                           contamination=contamination, iqr_k=1.5, random_state=config.RANDOM_STATE)

    # ------------------------------------------------------------------ reversibility
    def undo(self) -> bool:
        if not self.history:
            return False
        self.df = self.history.pop().snapshot
        return True

    def reset(self) -> "DataCleaner":
        self.df, self.history = self.original.copy(), []
        return self

    # ------------------------------------------------------------------ orchestration
    def apply_config(self, cfg: CleaningConfig) -> "DataCleaner":
        if cfg.standardize_names:
            self.standardize_column_names()
        if cfg.parse_numeric:
            self.parse_dirty_numeric()
        if cfg.standardize_dates:
            self.standardize_dates()
        if cfg.standardize_text:
            self.standardize_text()
        if cfg.remove_duplicates:
            self.remove_duplicates()
        if cfg.impute_strategy:
            self.impute_missing(cfg.impute_strategy)
        if cfg.outlier_method:
            self.handle_outliers(cfg.outlier_method, cfg.contamination)
        return self

    def history_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"step": i + 1, "action": r.label, "rows": f"{r.rows_before} → {r.rows_after}",
                              "columns": f"{r.cols_before} → {r.cols_after}",
                              "missing cells": f"{r.missing_before} → {r.missing_after}"}
                             for i, r in enumerate(self.history)])

    # ------------------------------------------------------------------ reproducible script
    def generate_python_script(self, input_path: str | None = None) -> str:
        return generate_python_script(self.history, input_path or self.source_name)


def _src(fn) -> str:
    return textwrap.dedent(inspect.getsource(fn)).rstrip() + "\n"


def generate_python_script(history: list[StepRecord], input_path: str = "input.csv") -> str:
    """Compile the recorded cleaning actions into a standalone, runnable `clean_pipeline.py`."""
    uses_iforest = any(r.func_name == "step_handle_outliers" for r in history)
    helpers = _CORE_HELPERS + (_IFOREST_HELPERS if uses_iforest else ())
    funcs = [_STEP_FUNCS[n] for n in dict.fromkeys(r.func_name for r in history)]
    consts = "\n".join(f"{n} = {getattr(T, n)!r}" for n in T.EMBEDDED_CONSTANTS)
    calls = "\n".join(
        f"    # {i}. {r.label}\n    df = {r.func_name}(df" + "".join(f", {k}={v!r}" for k, v in r.params.items()) + ")"
        for i, r in enumerate(history, 1)) or "    # (no cleaning steps were selected)"
    steps_doc = "\n".join(f"  {i}. {r.label}" for i, r in enumerate(history, 1)) or "  (none)"
    return f'''#!/usr/bin/env python3
"""Reproducible cleaning pipeline generated by Smart Data Wrangler on {datetime.now():%Y-%m-%d %H:%M}.

Steps applied (in order):
{steps_doc}

Usage:  python clean_pipeline.py --input {input_path} --output cleaned_data.csv
Requires: pandas>=2.1, numpy{", scikit-learn>=1.3" if uses_iforest else ""}{", openpyxl (for .xlsx input)"}
"""
import argparse
import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants
{consts}


# ---------------------------------------------------------------- helpers
{chr(10).join(_src(h) + chr(10) for h in helpers)}
# ---------------------------------------------------------------- cleaning steps
{chr(10).join(_src(f) + chr(10) for f in funcs)}
def load_data(path):
    """Loads CSV/Excel while preserving raw values such as 'N/A' and currency strings."""
    kw = dict(keep_default_na=False, na_values=[""])
    if str(path).lower().endswith((".xlsx", ".xlsm")):
        return pd.read_excel(path, engine="openpyxl", **kw)
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", **kw)


def run_pipeline(df):
{calls}
    return df


def main():
    parser = argparse.ArgumentParser(description="Reproduce the Smart Data Wrangler cleaning pipeline.")
    parser.add_argument("--input", default={input_path!r})
    parser.add_argument("--output", default="cleaned_data.csv")
    args = parser.parse_args()
    raw = load_data(args.input)
    cleaned = run_pipeline(raw)
    cleaned.to_csv(args.output, index=False)
    print(f"Cleaned {{len(raw)}} -> {{len(cleaned)}} rows; wrote {{args.output}}")


if __name__ == "__main__":
    main()
'''
