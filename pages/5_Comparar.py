"""
pages/5_Comparar.py
PACE Step 5 — Comparación de Datasets
Allows uploading a second dataset and comparing it against the first.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Comparar Datasets — PACE Clínico",
    layout="wide",
    page_icon="📊",
)

# CSS
_css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(_css_path):
    with open(_css_path, "r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="pace-header">
        <h1>📊 Comparación de Datasets</h1>
        <p>Compara tu dataset principal con un segundo dataset para evaluar su comparabilidad.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Guard: need first dataset
# ------------------------------------------------------------------
df1 = st.session_state.get("uploaded_df")

if df1 is None:
    st.warning("⚠️ Por favor carga primero un dataset en la página **1 · Plan**.")
    st.stop()

# ------------------------------------------------------------------
# File uploader for second dataset
# ------------------------------------------------------------------
st.subheader("Cargar segundo dataset")

from utils.file_loader import load_file

uploaded_file2 = st.file_uploader(
    "Cargar segundo dataset clínico",
    type=["csv", "xlsx", "xls", "txt", "pdf"],
    help="Formatos aceptados: CSV, Excel (.xlsx/.xls), texto (.txt), PDF con tablas.",
    key="compare_uploader",
)

if uploaded_file2 is None:
    st.info("Carga un segundo archivo para activar la comparación.")
    st.stop()

with st.spinner("Cargando segundo dataset…"):
    df2, error2 = load_file(uploaded_file2)

if error2:
    st.error(f"❌ Error al cargar el segundo archivo: {error2}")
    st.stop()

if df2 is None or df2.empty:
    st.error("El segundo archivo está vacío o no pudo procesarse.")
    st.stop()

st.success(f"✅ Segundo dataset cargado: **{uploaded_file2.name}** — {df2.shape[0]:,} filas × {df2.shape[1]} columnas")

# ------------------------------------------------------------------
# Side-by-side comparison
# ------------------------------------------------------------------
st.subheader("🔀 Comparación lado a lado")

target_col = st.session_state.get("target_col")

col_left, col_right = st.columns(2)


def dataset_summary(df: pd.DataFrame, label: str, target: str = None) -> dict:
    n_rows = len(df)
    n_cols = df.shape[1]
    missing_pct = df.isnull().mean().mean() * 100

    class_balance = "N/A"
    if target and target in df.columns:
        vc = df[target].value_counts()
        top_class = vc.index[0]
        top_pct = vc.iloc[0] / n_rows * 100
        class_balance = f"{top_class} ({top_pct:.1f}%)"

    return {
        "label": label,
        "rows": n_rows,
        "cols": n_cols,
        "missing_pct": missing_pct,
        "class_balance": class_balance,
    }


s1 = dataset_summary(df1, "Dataset 1 (Principal)", target_col)
s2 = dataset_summary(df2, "Dataset 2 (Comparación)", target_col)

with col_left:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{s1['label']}</div>
            <div class="metric-value">{s1['rows']:,}</div>
            <div class="metric-sublabel">filas × {s1['cols']} columnas</div>
            <hr style="border-color:rgba(0,212,255,0.2);margin:0.5rem 0;">
            <p style="font-size:0.85rem;color:#8892a4;">
                📉 Valores faltantes: {s1['missing_pct']:.1f}%<br>
                🏷️ Clase más frecuente: {s1['class_balance']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_right:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{s2['label']}</div>
            <div class="metric-value">{s2['rows']:,}</div>
            <div class="metric-sublabel">filas × {s2['cols']} columnas</div>
            <hr style="border-color:rgba(0,212,255,0.2);margin:0.5rem 0;">
            <p style="font-size:0.85rem;color:#8892a4;">
                📉 Valores faltantes: {s2['missing_pct']:.1f}%<br>
                🏷️ Clase más frecuente: {s2['class_balance']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# Column overlap
# ------------------------------------------------------------------
st.subheader("🔗 Solapamiento de Columnas")

shared_cols = [c for c in df1.columns if c in df2.columns]
col_overlap_pct = len(shared_cols) / max(len(df1.columns), len(df2.columns)) * 100

st.markdown(
    f"""
    <div class="recommendation-box">
        <strong>Columnas compartidas:</strong> {len(shared_cols)} de
        {max(len(df1.columns), len(df2.columns))} columnas
        ({col_overlap_pct:.1f}% solapamiento)<br>
        <em>{', '.join(shared_cols[:10])}{'…' if len(shared_cols) > 10 else ''}</em>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Overlay distribution for shared numeric columns (up to 5)
# ------------------------------------------------------------------
shared_numeric = [
    c for c in shared_cols
    if pd.api.types.is_numeric_dtype(df1[c]) and pd.api.types.is_numeric_dtype(df2[c])
]

if shared_numeric:
    st.subheader("📈 Distribuciones comparadas (columnas numéricas compartidas)")

    for col_name in shared_numeric[:5]:
        df1_hist = df1[[col_name]].dropna().copy()
        df1_hist["Dataset"] = "Dataset 1"
        df2_hist = df2[[col_name]].dropna().copy()
        df2_hist["Dataset"] = "Dataset 2"
        combined = pd.concat([df1_hist, df2_hist], ignore_index=True)

        fig_overlay = px.histogram(
            combined,
            x=col_name,
            color="Dataset",
            barmode="overlay",
            opacity=0.7,
            template="plotly_dark",
            title=f"Distribución comparada — {col_name}",
            color_discrete_sequence=["#00d4ff", "#7c3aed"],
            nbins=40,
        )
        fig_overlay.update_layout(margin=dict(t=50, b=30))
        st.plotly_chart(fig_overlay, use_container_width=True)
else:
    st.info("No se encontraron columnas numéricas compartidas para comparar distribuciones.")

# ------------------------------------------------------------------
# Comparability assessment
# ------------------------------------------------------------------
st.subheader("⚖️ Evaluación de Comparabilidad")

shape_similar = abs(len(df1) - len(df2)) / max(len(df1), len(df2)) < 0.5

verdict = (
    "✅ Datasets comparables"
    if col_overlap_pct > 60 and shape_similar
    else "⚠️ Datasets con diferencias significativas"
)

if col_overlap_pct > 60 and shape_similar:
    st.success(verdict)
else:
    reasons = []
    if col_overlap_pct <= 60:
        reasons.append(f"solapamiento de columnas bajo ({col_overlap_pct:.1f}% < 60%)")
    if not shape_similar:
        size_ratio = abs(len(df1) - len(df2)) / max(len(df1), len(df2)) * 100
        reasons.append(f"diferencia de tamaño significativa ({size_ratio:.1f}%)")
    st.warning(f"{verdict} — Razones: {'; '.join(reasons)}.")

# Summary radar comparing both datasets
st.subheader("📡 Radar de Comparación")

try:
    def _quality_scores(df: pd.DataFrame) -> list:
        completitud = df.notna().mean().mean() * 100
        unicidad = min(df.drop_duplicates().shape[0] / max(len(df), 1) * 100, 100.0)
        num_count = len(df.select_dtypes(include="number").columns)
        validez = 90.0 if num_count > 0 else 50.0
        has_dt = any("datetime" in str(dt) or "date" in str(dt).lower() for dt in df.dtypes)
        puntualidad = 100.0 if has_dt else 50.0
        return [completitud, 100.0, unicidad, validez, puntualidad]

    dims = ["Completitud", "Consistencia", "Unicidad", "Validez", "Puntualidad"]
    vals1 = _quality_scores(df1)
    vals2 = _quality_scores(df2)

    fig_comp_radar = go.Figure()
    for label, vals, color in [("Dataset 1", vals1, "#00d4ff"), ("Dataset 2", vals2, "#7c3aed")]:
        closed = vals + [vals[0]]
        fig_comp_radar.add_trace(go.Scatterpolar(
            r=closed,
            theta=dims + [dims[0]],
            fill="toself",
            fillcolor=color + "26",
            line=dict(color=color, width=2),
            name=label,
        ))

    fig_comp_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            bgcolor="rgba(13,18,36,0.9)",
        ),
        template="plotly_dark",
        title="Radar de Calidad — Dataset 1 vs Dataset 2",
        margin=dict(t=60, b=40, l=40, r=40),
        height=450,
    )
    st.plotly_chart(fig_comp_radar, use_container_width=True)
except Exception as exc:
    st.error(f"Error generando radar comparativo: {exc}")
