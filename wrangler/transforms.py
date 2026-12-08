"""
Pure, stateless data-cleaning building blocks.

Every function here is (a) used by the app through `DataCleaner` and (b) embedded VERBATIM
(via `inspect.getsource`) into the exported `clean_pipeline.py`, so the standalone script is
equivalent to the in-app pipeline by construction.

Compatibility: written to behave identically on pandas 2.1+ (object strings) and pandas 3.x
(`str` dtype) -- text detection goes through `is_text_series`, never `dtype == object`.
"""
import re

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ constants (embedded in the script too)
NULL_TOKENS = {"", "n/a", "na", "nan", "null", "none", "nil", "-", "--", "?", "missing", "unknown", "#n/a"}
CURRENCY_REGEX = r"(?i)(₹|\$|€|£|¥|\brs\.?|\binr\b|\busd\b|\beur\b)"
NUMERIC_REGEX = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
DATE_LIKE_REGEX = (r"^\s*(?:\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?"
                   r"|\d{1,2}[\s-]+[A-Za-z]{3,9}[\s,-]+\d{2,4}|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{2,4})\s*$")
ID_NAME_REGEX = r"(?i)(?:^|[^a-z])(?:id|uuid|idx|index|serial|sno|zip|pin|pincode)(?:[^a-z]|$)"
DIRTY_NUMERIC_THRESHOLD = 0.8
DATE_LIKE_THRESHOLD = 0.6
IFOREST_N_ESTIMATORS = 200
RANDOM_STATE = 42
EMBEDDED_CONSTANTS = ("NULL_TOKENS", "CURRENCY_REGEX", "NUMERIC_REGEX", "DATE_LIKE_REGEX", "ID_NAME_REGEX",
                      "DIRTY_NUMERIC_THRESHOLD", "DATE_LIKE_THRESHOLD", "IFOREST_N_ESTIMATORS", "RANDOM_STATE")


# ------------------------------------------------------------------ type helpers
def assert_unique_columns(df):
    dup = df.columns[df.columns.duplicated()].unique().tolist()
    if dup:
        raise ValueError(f"Duplicate column names are not supported: {dup}. Rename them first.")


def is_text_series(s):
    """True for object- or string-dtype columns (works on pandas 2.x and 3.x)."""
    return isinstance(s.dtype, pd.StringDtype) or pd.api.types.is_object_dtype(s)


def _to_float(s):
    """Any Series (string/object/nullable) -> float64 with NaN for missing/unparseable."""
    u = s.astype(object)
    u = u.where(u.notna(), np.nan)
    return pd.to_numeric(u, errors="coerce").astype(float)


def null_token_mask(s):
    """True where a TEXT cell is a null-like token ('N/A', 'null', '--', ...)."""
    if not is_text_series(s):
        return pd.Series(False, index=s.index)
    t = s.astype("string").str.strip().str.lower()
    return t.isin(NULL_TOKENS).fillna(False).astype(bool)


def missing_mask(s):
    """Real NaN/None plus null-like tokens."""
    return s.isna() | null_token_mask(s)


def to_numeric_clean(s):
    """'₹12,500' -> 12500.0 ; 'Rs. 899' -> 899.0 ; '(500)' -> -500.0 ; 'N/A' / garbage -> NaN."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    t = s.astype("string").str.strip()
    neg = t.str.match(r"^\(.*\)$").fillna(False).astype(bool)
    t = t.str.replace(CURRENCY_REGEX, "", regex=True).str.replace(r"[,\s()%]", "", regex=True)
    ok = t.str.fullmatch(NUMERIC_REGEX).fillna(False).astype(bool)
    out = _to_float(t.where(ok))
    return out.where(~neg, -out)


def suspected_dirty_numeric(s, threshold=DIRTY_NUMERIC_THRESHOLD):
    """Text column whose non-missing values are (almost all) numbers wearing symbols/commas/tokens."""
    if not is_text_series(s):
        return False
    valid = ~missing_mask(s)
    if valid.sum() == 0:
        return False
    return bool(to_numeric_clean(s[valid]).notna().mean() >= threshold)


def suspected_date(s, threshold=DATE_LIKE_THRESHOLD):
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if not is_text_series(s):
        return False
    vals = s[~missing_mask(s)].astype(str)
    if vals.empty:
        return False
    return bool(vals.str.match(DATE_LIKE_REGEX).fillna(False).astype(bool).mean() >= threshold)


def date_signature(value):
    """'05/03/2024' -> 'dd/dd/dddd' ; '5 Mar 2024' -> 'd aaa dddd' (used to measure format consistency)."""
    return re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "d", str(value).strip()))


def parse_dates(s):
    """ISO (yyyy-mm-dd) first; other forms are day-first (India default) unless the data proves month-first."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = s.astype("string").str.strip().where(~missing_mask(s))
    p = t.str.extract(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
    iso = pd.to_datetime({"year": _to_float(p[0]), "month": _to_float(p[1]), "day": _to_float(p[2])}, errors="coerce")
    is_iso = p[0].notna()
    rest = t.where(~is_iso)
    q = rest.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})")
    month_first = bool((_to_float(q[0]) > 12).sum() == 0 and (_to_float(q[1]) > 12).sum() > 0)
    other = pd.to_datetime(rest, dayfirst=not month_first, errors="coerce", format="mixed")
    return iso.fillna(other).astype("datetime64[ns]")


def to_snake_case(name):
    s = re.sub(r"%", " pct ", str(name))
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()
    return s or "column"


def _text_key(s):
    """Whitespace-collapsed, lower-cased text with null tokens -> NA (for dedupe & consistency checks)."""
    t = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
    return t.where(~t.isin(NULL_TOKENS).fillna(False).astype(bool))


def duplicate_mask(df, normalize=True, subset=None, keep="first"):
    """Boolean Series, True for rows that duplicate an earlier row.
    normalize=True also catches NEAR duplicates: case/whitespace variants, '₹1,299' vs '1299', date-format variants."""
    cols = list(subset) if subset else list(df.columns)
    key = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c]
        if normalize and is_text_series(s):
            if suspected_dirty_numeric(s):
                key[c] = to_numeric_clean(s)
            elif suspected_date(s):
                key[c] = parse_dates(s)
            else:
                key[c] = _text_key(s)
        else:
            key[c] = s
    return key.duplicated(keep=keep)


def _is_id_like(name, s):
    nn = s.dropna()
    if len(nn) < 2:
        return False
    uniq_ratio = nn.nunique() / len(nn)
    if re.search(ID_NAME_REGEX, str(name)) and uniq_ratio >= 0.9:
        return True
    return bool(uniq_ratio == 1.0 and (nn % 1 == 0).all() and nn.is_monotonic_increasing and len(nn) > 20)


def numeric_feature_frame(df, parse_dirty=True):
    """Model-ready numeric features. Numeric columns are isolated with select_dtypes(include='number') so
    string/object columns can never reach .abs() / scaling / IsolationForest. Dirty numeric strings are
    parsed (optional); constant, all-NaN and ID-like columns are dropped."""
    numeric_cols = set(df.select_dtypes(include="number").columns)
    feats = {}
    for c in df.columns:
        if c in numeric_cols:
            feats[c] = df[c].astype(float)
        elif parse_dirty and suspected_dirty_numeric(df[c]):
            feats[c] = to_numeric_clean(df[c])
    out = pd.DataFrame(feats, index=df.index).replace([np.inf, -np.inf], np.nan)
    keep = [c for c in out.columns
            if out[c].notna().sum() >= 2 and out[c].nunique(dropna=True) > 1 and not _is_id_like(c, out[c])]
    return out[keep].select_dtypes(include="number")


def build_iforest_pipeline(contamination, random_state=RANDOM_STATE, n_estimators=IFOREST_N_ESTIMATORS):
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("iforest", IsolationForest(n_estimators=n_estimators, contamination=contamination,
                                                 random_state=random_state))])


def iforest_flags(df, contamination, random_state=RANDOM_STATE, parse_dirty=True):
    """Boolean Series (True = Isolation-Forest outlier); all False when there is nothing to model."""
    X = numeric_feature_frame(df, parse_dirty=parse_dirty)
    if X.shape[1] == 0 or len(X) < 10:
        return pd.Series(False, index=df.index)
    labels = build_iforest_pipeline(contamination, random_state).fit_predict(X)
    return pd.Series(labels == -1, index=df.index)


# ------------------------------------------------------------------ cleaning steps (df -> df)
def step_standardize_column_names(df):
    out, seen, names = df.copy(), {}, []
    for c in df.columns:
        base = to_snake_case(c)
        seen[base] = seen.get(base, 0) + 1
        names.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    out.columns = names
    return out


def step_parse_dirty_numeric(df, columns=None):
    out = df.copy()
    cols = list(columns) if columns else [c for c in df.columns if suspected_dirty_numeric(df[c])]
    for c in cols:
        out[c] = to_numeric_clean(out[c])
    return out


def step_standardize_dates(df, columns=None):
    out = df.copy()
    cols = list(columns) if columns else [c for c in df.columns
                                          if not pd.api.types.is_datetime64_any_dtype(df[c]) and suspected_date(df[c])]
    for c in cols:
        out[c] = parse_dates(out[c])
    return out


def step_standardize_text(df, columns=None, max_unique_ratio=0.95):
    """Trim/collapse whitespace and unify case variants to the most frequent spelling ('delhi', 'DELHI ' -> 'Delhi')."""
    out = df.copy()
    if columns:
        cols = list(columns)
    else:
        cols = [c for c in df.columns if is_text_series(df[c]) and not suspected_dirty_numeric(df[c])
                and not suspected_date(df[c])]
    for c in cols:
        t = out[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        nn = t.dropna()
        if nn.empty or nn.nunique() / len(nn) > max_unique_ratio:
            continue
        key = t.str.lower()
        pairs = pd.DataFrame({"k": key, "v": t}).dropna()
        cnt = pairs.groupby(["k", "v"]).size().reset_index(name="n")
        cnt["pref"] = cnt["v"].map(lambda x: x.istitle())
        cnt = cnt.sort_values(["k", "n", "pref", "v"], ascending=[True, False, False, True])
        canon = cnt.drop_duplicates("k").set_index("k")["v"]
        out[c] = key.map(canon)
    return out


def step_remove_duplicates(df, subset=None, normalize=True, keep="first"):
    return df.loc[~duplicate_mask(df, normalize=normalize, subset=subset, keep=keep)].reset_index(drop=True)


def step_impute_missing(df, strategy="median", columns=None):
    if strategy not in ("median", "mean", "mode", "drop_rows"):
        raise ValueError("strategy must be one of: median, mean, mode, drop_rows")
    out = df.copy()
    cols = list(columns) if columns else list(out.columns)
    for c in cols:                                   # null-like tokens ('N/A', '--') become real NaN first
        if is_text_series(out[c]):
            out[c] = out[c].where(~null_token_mask(out[c]))
    if strategy == "drop_rows":
        return out.dropna(subset=cols).reset_index(drop=True)
    for c in cols:
        s = out[c]
        if not s.isna().any():
            continue
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if numeric and strategy in ("median", "mean"):
            fill = s.median() if strategy == "median" else s.mean()
        else:                                        # categorical / date columns (or strategy == 'mode')
            m = s.mode(dropna=True)
            if m.empty:
                continue
            fill = m.iloc[0]
        out[c] = s.fillna(fill)
    return out


def step_handle_outliers(df, method="remove_outliers", contamination=0.05, iqr_k=1.5, random_state=RANDOM_STATE):
    """Isolation-Forest rows are removed, or kept but winsorized to the IQR fences (numeric columns only)."""
    if method not in ("remove_outliers", "cap_iqr_winsorize"):
        raise ValueError("method must be 'remove_outliers' or 'cap_iqr_winsorize'")
    flags = iforest_flags(df, contamination, random_state, parse_dirty=False)
    if method == "remove_outliers":
        return df.loc[~flags].reset_index(drop=True)
    out = df.copy()
    for c in out.select_dtypes(include="number").columns:
        s = out[c]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        lo, hi = q1 - iqr_k * (q3 - q1), q3 + iqr_k * (q3 - q1)
        is_int = pd.api.types.is_integer_dtype(s)
        if is_int:
            lo, hi = np.ceil(lo), np.floor(hi)
        capped = s.where(~flags, s.clip(lo, hi))
        out[c] = capped.round().astype(s.dtype) if is_int else capped
    return out
