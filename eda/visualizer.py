"""Interactive Plotly charts. Backgrounds are transparent and no hard-coded text colours are used, so figures
inherit Streamlit's light/dark theme (st.plotly_chart default theme="streamlit")."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from wrangler import transforms as T

INLIER, OUTLIER, ACCENT = "#4C9BE8", "#EF553B", "#00CC96"


def _style(fig, title: str = "", height: int = 420):
    fig.update_layout(title=title, height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=40, r=20, t=60, b=40), legend=dict(orientation="h", y=-0.2))
    return fig


def _note(fig, text: str):
    fig.add_annotation(text=text, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=14))
    return fig


# ------------------------------------------------------------------ a) missing values + health breakdown
def missing_and_health_chart(profile_df: pd.DataFrame, report) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6], horizontal_spacing=0.12,
                        subplot_titles=("Data health breakdown", "Missing values by column (%)"))
    sub = report.subscores()
    fig.add_trace(go.Bar(x=list(sub.keys()), y=list(sub.values()), name="Sub-score",
                         marker_color=[ACCENT if v >= 80 else "#FFA15A" if v >= 60 else OUTLIER for v in sub.values()],
                         text=[f"{v:.0f}" for v in sub.values()], textposition="outside"), row=1, col=1)
    fig.update_yaxes(range=[0, 110], title_text="score (0-100)", row=1, col=1)
    p = profile_df.sort_values("missing_pct", ascending=True)
    fig.add_trace(go.Bar(x=p["missing_pct"], y=p["column"], orientation="h", name="Missing %", marker_color=INLIER,
                         text=[f"{v:.1f}%" for v in p["missing_pct"]], textposition="outside"), row=1, col=2)
    fig.update_xaxes(title_text="% missing", row=1, col=2)
    fig.update_layout(showlegend=False)
    return _style(fig, f"Overall health {report.overall:.0f}/100 (grade {report.grade})", height=440)


# ------------------------------------------------------------------ b) Isolation Forest scatter
def outlier_scatter(result, mode: str = "auto", x: str | None = None, y: str | None = None) -> go.Figure:
    """mode: 'auto' (PCA when >=3 features else top-2), 'pca', 'top2', or pass x & y feature names."""
    labels = result.frame["anomaly_label"].to_numpy()
    feats = result.features
    fig = go.Figure()
    if len(feats) == 0:
        return _note(go.Figure(), "No numeric features available")
    if x and y and x in feats and y in feats:
        px_, py_ = result.feature_values[x].to_numpy(), result.feature_values[y].to_numpy()
        xt, yt = x, y
    elif len(feats) >= 2 and (mode == "pca" or (mode == "auto" and len(feats) >= 3)):
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=0)
        comp = pca.fit_transform(result.scaled)
        px_, py_ = comp[:, 0], comp[:, 1]
        xt, yt = f"PC1 ({pca.explained_variance_ratio_[0]:.0%} var)", f"PC2 ({pca.explained_variance_ratio_[1]:.0%} var)"
    elif len(feats) >= 2:                                  # top-2 features by mean |z| over flagged rows
        flagged = labels == -1
        strength = np.abs(result.scaled[flagged]).mean(axis=0) if flagged.any() else result.scaled.std(axis=0)
        a, b = np.argsort(-strength)[:2]
        px_, py_ = result.feature_values.iloc[:, a].to_numpy(), result.feature_values.iloc[:, b].to_numpy()
        xt, yt = feats[a], feats[b]
    else:                                                  # single feature: value vs row position
        px_, py_ = np.arange(len(labels)), result.feature_values.iloc[:, 0].to_numpy()
        xt, yt = "row position", feats[0]
    idx = result.frame.index.astype(str)
    for flag, name, color in ((1, "Inliers", INLIER), (-1, "Outliers", OUTLIER)):
        m = labels == flag
        hover = [f"row {i}<br>score {s:.2f}<br>{e}" for i, s, e in
                 zip(idx[m], result.frame["anomaly_score"][m], result.frame["explanation"][m])]
        fig.add_trace(go.Scatter(x=px_[m], y=py_[m], mode="markers", name=f"{name} ({int(m.sum())})",
                                 marker=dict(color=color, size=9 if flag == -1 else 6, opacity=0.9 if flag == -1 else 0.55,
                                             symbol="x" if flag == -1 else "circle"), text=hover, hoverinfo="text"))
    fig.update_xaxes(title_text=xt); fig.update_yaxes(title_text=yt)
    return _style(fig, f"Isolation Forest — {result.n_outliers} outliers flagged (contamination {result.contamination:.0%})")


# ------------------------------------------------------------------ c) before vs after distribution
def before_after_distribution(before: pd.Series, after: pd.Series, name: str = "") -> go.Figure:
    b, a = T.to_numeric_clean(before).dropna(), T.to_numeric_clean(after).dropna()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=False, row_heights=[0.65, 0.35], vertical_spacing=0.12,
                        subplot_titles=("Histogram (overlay)", "Box plot"))
    for s, label, color in ((b, "Before", OUTLIER), (a, "After", ACCENT)):
        fig.add_trace(go.Histogram(x=s, name=label, opacity=0.6, marker_color=color, nbinsx=40), row=1, col=1)
        fig.add_trace(go.Box(x=s, name=label, marker_color=color, boxpoints="outliers", showlegend=False), row=2, col=1)
    fig.update_layout(barmode="overlay")
    return _style(fig, f"Before vs After: {name}", height=520)


# ------------------------------------------------------------------ d) correlation heatmap
def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    X = T.numeric_feature_frame(df, parse_dirty=True)
    if X.shape[1] < 2:
        return _note(_style(go.Figure(), "Numeric correlation heatmap"), "Need at least 2 numeric columns")
    corr = X.corr().round(2)
    fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1,
                               colorscale="RdBu", reversescale=True, text=corr.to_numpy(),
                               texttemplate="%{text}", colorbar=dict(title="r")))
    return _style(fig, "Numeric correlation heatmap (Pearson)", height=480)
