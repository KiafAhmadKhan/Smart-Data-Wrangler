"""CSV / Excel loading that PRESERVES raw values ('N/A', '₹12,500') so the profiler can see real-world dirt."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

_READ_KW = dict(keep_default_na=False, na_values=[""])


def load_dataframe(source, filename: str | None = None) -> pd.DataFrame:
    """source: path, bytes, or file-like (Streamlit UploadedFile). Format is chosen from the file extension."""
    name = (filename or getattr(source, "name", None) or (str(source) if isinstance(source, (str, Path)) else "")).lower()
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    if name.endswith((".xlsx", ".xlsm")):
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_excel(source, engine="openpyxl", **_READ_KW)
    if not name.endswith((".csv", ".txt")) and name:
        raise ValueError(f"Unsupported file type: {name}. Upload a .csv or .xlsx file.")
    last_err = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, encoding=enc, **_READ_KW)
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"Could not decode CSV file: {last_err}")
