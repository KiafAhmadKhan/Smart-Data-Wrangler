"""Smart Data Wrangler: AI Data Cleaning & Auto-EDA Copilot  --  run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

import config
from ai_copilot.gemini_advisor import DatasetContext, GeminiAdvisor
from eda import visualizer as viz
from ml_engine.outlier_detector import detect_outliers
from profiler.health_check import compute_health, profile_columns
from wrangler import transforms as T
from wrangler.cleaner import CleaningConfig, DataCleaner
from wrangler.loader import load_dataframe

st.set_page_config(page_title="Smart Data Wrangler", page_icon="🧹", layout="wide")
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden; height: 0; position: fixed;}
[data-testid="stAppDeployButton"] {display: none;}
[data-testid="stHeaderActionElements"] {display: none;}
.block-container {padding-top: 1.5rem;}
</style>
""", unsafe_allow_html=True)

S = st.session_state


def _memo(tag, df, fn, *extra):
    """Streamlit re-runs this whole script on every click; cache expensive results per (tag, dataframe, params).
    The cache holds a reference to `df`, so an `is` check makes id-reuse after garbage collection impossible."""
    cache = S.setdefault("_memo", {})
    key = (tag, id(df), extra)
    hit = cache.get(key)
    if hit is not None and hit[0] is df:
        return hit[1]
    value = fn()
    if len(cache) > 40:
        cache.clear()
    cache[key] = (df, value)
    return value


def _profile(df):
    return _memo("profile", df, lambda: (profile_columns(df), compute_health(df)))


def _set_dataset(df: pd.DataFrame, name: str):
    S.update(df_raw=df, df_name=name, cleaner=None, outliers=None, chat=[], ai_summary=None, ai_plan=None)


# ====================================================================== sidebar: data + API key
with st.sidebar:
    st.title("🧹 Smart Data Wrangler")
    st.caption("AI data cleaning & auto-EDA copilot")
    up = st.file_uploader("Upload a dataset", type=["csv", "xlsx"])
    if up is not None and S.get("_uploaded_id") != (up.name, up.size):
        try:
            _set_dataset(load_dataframe(up, up.name), up.name)
            S["_uploaded_id"] = (up.name, up.size)
        except Exception as exc:
            st.error(f"Could not read file: {exc}")
    if st.button("Load Sample Dirty Dataset"):
        _set_dataset(load_dataframe(config.SAMPLE_DATASET_PATH), config.SAMPLE_DATASET_PATH.name)
    st.divider()
    st.text_input("Gemini API key (optional)", type="password", key="api_key_input",
                  help="Leave empty to use the GEMINI_API_KEY environment variable, or run fully offline.")
    advisor = GeminiAdvisor(api_key=S.get("api_key_input"))
    st.caption(f"AI mode: **{'Gemini (' + config.GEMINI_MODEL + ')' if advisor.mode == 'gemini' else 'Offline rule-based advisor'}**")

if S.get("df_raw") is None:
    st.title("Smart Data Wrangler")
    st.info("👈 Upload a CSV/Excel file or click **Load Sample Dirty Dataset** in the sidebar to begin.")
    st.stop()

raw: pd.DataFrame = S["df_raw"]
profile_df, health = _profile(raw)
d = health.details

tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Health & Profiler", "🌲 Outlier Lab", "🛠️ Data Wrangler & Code Export",
                                  "🤖 Auto-EDA & Gemini Copilot"])

# ====================================================================== Tab 1
with tab1:
    st.subheader(f"Profile of `{S['df_name']}`")
    c = st.columns(5)
    c[0].metric("Rows", f"{len(raw):,}")
    c[1].metric("Columns", raw.shape[1])
    c[2].metric("Health score", f"{health.overall:.0f}/100", f"grade {health.grade}", delta_color="off")
    c[3].metric("Duplicate %", f"{d['duplicate_pct']:.1f}%")
    c[4].metric("Missing %", f"{d['missing_pct']:.1f}%")
    s = st.columns(4)
    for col, (k, v) in zip(s, health.subscores().items()):
        col.metric(k, f"{v:.0f}")
    st.plotly_chart(viz.missing_and_health_chart(profile_df, health))
    st.markdown("##### Column diagnostics")
    st.dataframe(profile_df)
    with st.expander("Raw data preview"):
        st.dataframe(raw.head(100))

# ====================================================================== Tab 2
with tab2:
    st.subheader("Isolation Forest Outlier Lab")
    cont = st.slider("Contamination (expected share of outliers)", config.MIN_CONTAMINATION, config.MAX_CONTAMINATION,
                     config.DEFAULT_CONTAMINATION, 0.01, key="contamination")
    try:
        result = _memo("iforest", raw, lambda: detect_outliers(raw, cont), cont)
        S["outliers"] = result
        k = st.columns(3)
        k[0].metric("Rows flagged", result.n_outliers)
        k[1].metric("Share of rows", f"{100 * result.n_outliers / len(raw):.1f}%")
        k[2].metric("Numeric features used", len(result.features))
        st.caption("Features: " + ", ".join(result.features) +
                   (f"  |  excluded (non-numeric / ID-like): {', '.join(result.dropped_columns)}" if result.dropped_columns else ""))
        missed = result.missed_extreme_index
        if missed:
            st.warning(f"{len(missed)} row(s) contain a single-column extreme (beyond 3×IQR) that Isolation Forest did **not** flag — "
                       "it can miss a lone extreme value when there are many numeric columns. Raise the contamination or review them below.")
            with st.expander("Extreme values not flagged by Isolation Forest"):
                st.dataframe(raw.loc[missed])
        mode = st.radio("Scatter projection", ["auto", "pca", "top2"], horizontal=True)
        st.plotly_chart(viz.outlier_scatter(result, mode=mode))
        st.markdown("##### Flagged anomalies (most anomalous first)")
        st.dataframe(result.flagged_table(raw))
    except ValueError as exc:
        S["outliers"] = None
        st.warning(str(exc))

# ====================================================================== Tab 3
with tab3:
    st.subheader("Interactive Data Wrangler")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Cleaning steps** (applied in a fixed, safe order)")
        o_names = st.checkbox("Standardize column names (snake_case)", value=True)
        o_num = st.checkbox("Parse dirty numeric strings (₹12,500 → 12500)", value=True)
        o_date = st.checkbox("Standardize date columns", value=True)
        o_text = st.checkbox("Standardize text (case / whitespace variants)", value=True)
        o_dup = st.checkbox("Remove duplicate rows (exact + near)", value=True,
                            help="Rows identical in EVERY column are treated as duplicates. Untick this if repeated rows are legitimate "
                                 "(e.g. two identical purchases) and the table has no ID/timestamp column.")
    with right:
        impute = st.selectbox("Missing-value strategy", ["median", "mean", "mode", "drop_rows", "(skip)"])
        outlier_method = st.selectbox("Isolation Forest outliers", ["(skip)", "cap_iqr_winsorize", "remove_outliers"])
        st.caption(f"Uses the contamination set in the Outlier Lab: **{S.get('contamination', config.DEFAULT_CONTAMINATION):.2f}**")
    if outlier_method != "(skip)" and not o_num:
        st.warning("Outlier handling only sees columns that are already numeric — enable *Parse dirty numeric strings*.")

    if st.button("Apply Cleaning Pipeline", type="primary"):
        cfg = CleaningConfig(o_names, o_num, o_date, o_text, o_dup, None if impute == "(skip)" else impute,
                             None if outlier_method == "(skip)" else outlier_method,
                             S.get("contamination", config.DEFAULT_CONTAMINATION))
        try:
            S["cleaner"] = DataCleaner(raw, S["df_name"]).apply_config(cfg)
        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")

    cleaner: DataCleaner | None = S.get("cleaner")
    if cleaner is not None:
        cleaned = cleaner.df
        h2 = _profile(cleaned)[1]
        st.markdown("##### Before vs After")
        m = st.columns(5)
        m[0].metric("Rows", f"{len(cleaned):,}", f"{len(cleaned) - len(raw):+,}")
        m[1].metric("Missing cells", h2.details["missing_cells"], f"{h2.details['missing_cells'] - d['missing_cells']:+d}", delta_color="inverse")
        m[2].metric("Duplicate rows", h2.details["duplicate_rows"], f"{h2.details['duplicate_rows'] - d['duplicate_rows']:+d}", delta_color="inverse")
        m[3].metric("Invalid cells", h2.details["invalid_cells"], f"{h2.details['invalid_cells'] - d['invalid_cells']:+d}", delta_color="inverse")
        m[4].metric("Health score", f"{h2.overall:.0f}", f"{h2.overall - health.overall:+.1f}")
        st.markdown("##### Applied steps")
        st.dataframe(cleaner.history_frame())
        b1, b2 = st.columns(2)
        if b1.button("Undo last step") and cleaner.undo():
            st.rerun()
        if b2.button("Reset to original"):
            cleaner.reset()
            st.rerun()

        feats = list(T.numeric_feature_frame(raw, parse_dirty=True).columns)
        if feats:
            pick = st.selectbox("Compare distribution of", feats)
            after_col = pick if pick in cleaned.columns else T.to_snake_case(pick)
            if after_col in cleaned.columns:
                st.plotly_chart(viz.before_after_distribution(raw[pick], cleaned[after_col], pick))
        st.markdown("##### Cleaned data")
        st.dataframe(cleaned.head(200))
        script = cleaner.generate_python_script(input_path=S["df_name"])
        d1, d2 = st.columns(2)
        d1.download_button("Download Cleaned CSV", cleaned.to_csv(index=False).encode("utf-8"),
                           file_name="cleaned_data.csv", mime="text/csv")
        d2.download_button("Download Python Script (.py)", script.encode("utf-8"),
                           file_name="clean_pipeline.py", mime="text/x-python")
        with st.expander("Preview generated clean_pipeline.py"):
            st.code(script, language="python")
    else:
        st.info("Choose steps and click **Apply Cleaning Pipeline**.")

# ====================================================================== Tab 4
with tab4:
    st.subheader("Auto-EDA & Gemini Copilot")
    cleaner = S.get("cleaner")
    which = st.radio("Dataset", ["Original", "Cleaned"] if cleaner is not None else ["Original"], horizontal=True)
    active = cleaner.df if which == "Cleaned" and cleaner is not None else raw
    a_profile, a_health = _profile(active)
    ctx = DatasetContext(active, a_profile, a_health, S.get("outliers") if which == "Original" else None, S["df_name"])
    st.plotly_chart(viz.correlation_heatmap(active))
    st.plotly_chart(viz.missing_and_health_chart(a_profile, a_health))

    c1, c2 = st.columns(2)
    if c1.button("Generate AI Executive Summary"):
        with st.spinner("Analysing…"):
            S["ai_summary"] = advisor.executive_insights(ctx)
    if c2.button("Recommend Cleaning Plan"):
        with st.spinner("Planning…"):
            S["ai_plan"] = advisor.recommend_cleaning_plan(ctx)
    for key, title in (("ai_summary", "Executive insights"), ("ai_plan", "Cleaning plan")):
        r = S.get(key)
        if r is not None:
            st.markdown(f"##### {title}  \n*source: {r.source}*" + (f" — _{r.error}_" if r.error else ""))
            st.markdown(r.text)

    st.markdown("##### Ask a question about your data")
    for msg in S.get("chat", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    q = st.chat_input("e.g. What is the average Quantity? Which columns have missing values?")
    if q:
        S.setdefault("chat", [])
        with st.chat_message("user"):
            st.markdown(q)
        reply = advisor.chat(q, ctx, S["chat"])
        with st.chat_message("assistant"):
            st.markdown(reply.text)
            st.caption(f"source: {reply.source}")
        S["chat"] += [{"role": "user", "content": q}, {"role": "assistant", "content": reply.text}]
