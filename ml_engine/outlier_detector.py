"""Isolation Forest outlier lab: SimpleImputer(median) -> StandardScaler -> IsolationForest.

Numeric features are isolated with select_dtypes(include="number") (plus parsed dirty-numeric strings), so
string/object columns can never raise inside scaling or the forest. Each flagged row gets a human-readable
explanation built from per-feature z-scores in the scaled space.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from wrangler import transforms as T


@dataclass
class OutlierResult:
    frame: pd.DataFrame            # index == input index; anomaly_label (-1/1), anomaly_score (0-1), explanation
    features: list
    feature_values: pd.DataFrame   # parsed numeric inputs (NaN preserved)
    scaled: np.ndarray             # imputed + standardised matrix actually seen by the forest
    contamination: float
    dropped_columns: list = field(default_factory=list)
    iqr_extreme_mask: pd.Series | None = None     # rows with a single-column value beyond 3xIQR (any feature)

    @property
    def missed_extreme_index(self) -> list:
        """Rows with an extreme single-column value that Isolation Forest did NOT flag (known IF blind spot:
        a lone extreme column is diluted as the number of features grows)."""
        if self.iqr_extreme_mask is None:
            return []
        return self.frame.index[self.iqr_extreme_mask.to_numpy() & (self.frame["anomaly_label"] == 1).to_numpy()].tolist()

    @property
    def n_outliers(self) -> int:
        return int((self.frame["anomaly_label"] == -1).sum())

    @property
    def outlier_index(self) -> list:
        return self.frame.index[self.frame["anomaly_label"] == -1].tolist()

    def flagged_table(self, df: pd.DataFrame) -> pd.DataFrame:
        idx = self.outlier_index
        out = df.loc[idx].copy()
        out.insert(0, "anomaly_score", self.frame.loc[idx, "anomaly_score"].round(3))
        out["why_flagged"] = self.frame.loc[idx, "explanation"]
        return out.sort_values("anomaly_score", ascending=False)

    def feature_contributions(self, row_label) -> pd.DataFrame:
        """Per-feature |z| share of the deviation for one row (sums to 100%)."""
        pos = self.frame.index.get_loc(row_label)
        z = self.scaled[pos]
        share = np.abs(z) / max(np.abs(z).sum(), 1e-12) * 100
        return (pd.DataFrame({"feature": self.features, "value": self.feature_values.iloc[pos].to_numpy(),
                              "z_score": z.round(2), "contribution_pct": share.round(1)})
                .sort_values("contribution_pct", ascending=False).reset_index(drop=True))


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.2f}".rstrip("0").rstrip(".")


class OutlierDetector:
    def __init__(self, contamination: float = config.DEFAULT_CONTAMINATION, random_state: int = config.RANDOM_STATE,
                 n_estimators: int = config.IFOREST_N_ESTIMATORS, parse_dirty: bool = True, top_k: int = 3):
        if not config.MIN_CONTAMINATION <= contamination <= config.MAX_CONTAMINATION:
            raise ValueError(f"contamination must be within [{config.MIN_CONTAMINATION}, {config.MAX_CONTAMINATION}]")
        self.contamination, self.random_state = contamination, random_state
        self.n_estimators, self.parse_dirty, self.top_k = n_estimators, parse_dirty, top_k

    def fit_detect(self, df: pd.DataFrame) -> OutlierResult:
        T.assert_unique_columns(df)
        if len(df) < config.MIN_ROWS_FOR_OUTLIERS:
            raise ValueError(f"Need at least {config.MIN_ROWS_FOR_OUTLIERS} rows for outlier detection (got {len(df)}).")
        X = T.numeric_feature_frame(df, parse_dirty=self.parse_dirty)
        if X.shape[1] == 0:
            raise ValueError("No usable numeric columns (constant, empty and ID-like columns are excluded).")
        pipe = T.build_iforest_pipeline(self.contamination, self.random_state, self.n_estimators)
        labels = pipe.fit_predict(X)
        raw = -pipe.score_samples(X)                                    # higher = more anomalous
        span = raw.max() - raw.min()
        score = (raw - raw.min()) / span if span > 0 else np.zeros_like(raw)
        scaled = pipe[:-1].transform(X)
        med = X.median()
        expl = pd.Series("", index=df.index, dtype=object)
        for pos in np.flatnonzero(labels == -1):
            z = scaled[pos]
            order = np.argsort(-np.abs(z))[: self.top_k]
            total = max(np.abs(z).sum(), 1e-12)
            parts = [f"{X.columns[j]}={_fmt(X.iloc[pos, j])} ({z[j]:+.1f}σ, typical {_fmt(med.iloc[j])}, "
                     f"{100 * abs(z[j]) / total:.0f}% of deviation)"
                     for j in order if not np.isnan(X.iloc[pos, j]) and abs(z[j]) > 0.5]
            expl.iloc[pos] = "Unusual: " + "; ".join(parts) if parts else "Unusual combination of values"
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        extreme = ((X < q1 - config.EXTREME_IQR_K * iqr) | (X > q3 + config.EXTREME_IQR_K * iqr)).any(axis=1)
        frame = pd.DataFrame({"anomaly_label": labels, "anomaly_score": score, "explanation": expl}, index=df.index)
        return OutlierResult(frame, list(X.columns), X, scaled, self.contamination,
                             [c for c in df.columns if c not in X.columns], extreme)


def detect_outliers(df: pd.DataFrame, contamination: float = config.DEFAULT_CONTAMINATION, **kw) -> OutlierResult:
    return OutlierDetector(contamination=contamination, **kw).fit_detect(df)
