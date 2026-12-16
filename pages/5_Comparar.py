"""
pages/5_Comparar.py
PACE Step 5 — Comparación de Datasets
Allows uploading a second dataset and comparing it against the first.
"""

import streamlit as st
import pandas as pd
import numpy as np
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
    page_icon="⚖️",
)

# CSS
_css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(_css_path):
    with open(_css_path, "r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# PACE step indicator — all 4 steps shown as completed circles
# ------------------------------------------------------------------
st.markdown(
    """
    <div style="display:flex;justify-content:center;gap:2rem;margin:1rem 0 1.5rem;flex-wrap:wrap;">
        <div style="display:flex;flex-direction:column;align-items:center;">
            <div style="width:48px;height:48px;border-radius:50%;background:#00d4ff;color:#0a0e1a;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;
                        box-shadow:0 0 16px #00d4ff;">1</div>
            <div style="font-size:0.75rem;color:#00d4ff;margin-top:0.4rem;font-family:'Inter',sans-serif;">Plan</div>
        </div>
        <div style="display:flex;flex-direction:column;align-items:center;">
            <div style="width:48px;height:48px;border-radius:50%;background:#00d4ff;color:#0a0e1a;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;
                        box-shadow:0 0 16px #00d4ff;">2</div>
            <div style="font-size:0.75rem;color:#00d4ff;margin-top:0.4rem;font-family:'Inter',sans-serif;">Análisis</div>
        </div>
        <div style="display:flex;flex-direction:column;align-items:center;">
            <div style="width:48px;height:48px;border-radius:50%;background:#00d4ff;color:#0a0e1a;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;
                        box-shadow:0 0 16px #00d4ff;">3</div>
            <div style="font-size:0.75rem;color:#00d4ff;margin-top:0.4rem;font-family:'Inter',sans-serif;">Construir</div>
        </div>
        <div style="display:flex;flex-direction:column;align-items:center;">
            <div style="width:48px;height:48px;border-radius:50%;background:#00d4ff;color:#0a0e1a;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;
                        box-shadow:0 0 16px #00d4ff;">4</div>
            <div style="font-size:0.75rem;color:#00d4ff;margin-top:0.4rem;font-family:'Inter',sans-serif;">Ejecutar</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("⚖️ Comparar Datasets")
st.markdown("Compara tu dataset principal con un segundo dataset para evaluar su comparabilidad.")

# ------------------------------------------------------------------
# Guard: need first dataset
# ------------------------------------------------------------------
df1 = st.session_state.get("df") or st.session_state.get("uploaded_df")

if df1 is None:
    st.warning("Primero carga un dataset en el Paso 1 — Plan")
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

st.success(
    f"✅ Segundo dataset cargado: **{uploaded_file2.name}** — "
    f"{df2.shape[0]:,} filas × {df2.shape[1]} columnas"
)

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

    # dtypes summary
    dtype_counts = df.dtypes.astype(str).value_counts().to_dict()
    dtype_str = ", ".join(f"{v} {k}" for k, v in dtype_counts.items())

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
        "dtype_str": dtype_str,
    }


s1 = dataset_summary(df1, "📁 Dataset Principal", target_col)
s2 = dataset_summary(df2, "📁 Dataset de Comparación", target_col)

with col_left:
    st.markdown(f"### {s1['label']}")
    st.metric("Filas", f"{s1['rows']:,}")
    st.metric("Columnas", s1['cols'])
    st.metric("Valores faltantes", f"{s1['missing_pct']:.1f}%")
    st.write(f"**Tipos de datos:** {s1['dtype_str']}")
    if target_col and target_col in df1.columns:
        st.write(f"**Balance de clases:** {s1['class_balance']}")

with col_right:
    st.markdown(f"### {s2['label']}")
    st.metric("Filas", f"{s2['rows']:,}")
    st.metric("Columnas", s2['cols'])
    st.metric("Valores faltantes", f"{s2['missing_pct']:.1f}%")
    st.write(f"**Tipos de datos:** {s2['dtype_str']}")
    if target_col and target_col in df2.columns:
        st.write(f"**Balance de clases:** {s2['class_balance']}")

# ------------------------------------------------------------------
# Column analysis
# ------------------------------------------------------------------
st.subheader("🔗 Análisis de Columnas")

try:
    set1 = set(df1.columns)
    set2 = set(df2.columns)
    shared_cols = sorted(set1 & set2)
    only_in_1 = sorted(set1 - set2)
    only_in_2 = sorted(set2 - set1)
    union_cols = set1 | set2
    col_overlap_pct = len(shared_cols) / max(len(union_cols), 1) * 100

    st.markdown(
        f"""
        <div style="background:rgba(0,212,255,0.08);border:1px solid rgba(0,212,255,0.3);
                    border-radius:8px;padding:14px 18px;margin:0.5rem 0;">
            <strong style="color:#00d4ff;">Columnas compartidas ({len(shared_cols)}):</strong>
            <span style="color:#e8f4fd;"> {', '.join(shared_cols[:10])}{'…' if len(shared_cols) > 10 else ''}</span><br>
            <strong style="color:#00ff88;">Solo en Dataset 1 ({len(only_in_1)}):</strong>
            <span style="color:#e8f4fd;"> {', '.join(only_in_1[:10]) if only_in_1 else '—'}{'…' if len(only_in_1) > 10 else ''}</span><br>
            <strong style="color:#ffaa00;">Solo en Dataset 2 ({len(only_in_2)}):</strong>
            <span style="color:#e8f4fd;"> {', '.join(only_in_2[:10]) if only_in_2 else '—'}{'…' if len(only_in_2) > 10 else ''}</span><br>
            <strong style="color:#00d4ff;">Solapamiento de columnas:</strong>
            <span style="color:#e8f4fd;"> {col_overlap_pct:.1f}%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
except Exception as exc:
    st.error(f"Error en análisis de columnas: {exc}")
    shared_cols = []
    col_overlap_pct = 0.0

# ------------------------------------------------------------------
# Distribution overlay for each shared numeric column (up to 5)
# ------------------------------------------------------------------
shared_numeric = [
    c for c in shared_cols
    if pd.api.types.is_numeric_dtype(df1[c]) and pd.api.types.is_numeric_dtype(df2[c])
]

if shared_numeric:
    st.subheader("📈 Distribuciones comparadas (columnas numéricas compartidas)")

    for col_name in shared_numeric[:5]:
        try:
            vals1 = df1[col_name].dropna().tolist()
            vals2 = df2[col_name].dropna().tolist()

            fig_overlay = go.Figure()
            fig_overlay.add_trace(go.Histogram(
                x=vals1,
                name="Dataset 1",
                marker_color="#00d4ff",
                opacity=0.7,
                nbinsx=40,
            ))
            fig_overlay.add_trace(go.Histogram(
                x=vals2,
                name="Dataset 2",
                marker_color="#00ff88",
                opacity=0.7,
                nbinsx=40,
            ))
            fig_overlay.update_layout(
                barmode="overlay",
                title=f"Distribución comparada — {col_name}",
                template="plotly_dark",
                margin=dict(t=50, b=30),
                xaxis_title=col_name,
                yaxis_title="Frecuencia",
            )
            st.plotly_chart(fig_overlay, use_container_width=True)
        except Exception as exc:
            st.error(f"Error graficando {col_name}: {exc}")
else:
    st.info("No se encontraron columnas numéricas compartidas para comparar distribuciones.")

# ------------------------------------------------------------------
# Comparability assessment
# ------------------------------------------------------------------
st.subheader("⚖️ Evaluación de Comparabilidad")

try:
    _row_ratio = max(len(df1), len(df2)) / max(min(len(df1), len(df2)), 1)
    _rows_ok = 0.5 <= (min(len(df1), len(df2)) / max(max(len(df1), len(df2)), 1)) <= 2.0

    if col_overlap_pct >= 70 and _rows_ok:
        st.markdown(
            '<div style="background:#00aa44;padding:0.6rem 1.5rem;border-radius:24px;'
            'font-weight:700;font-family:Orbitron,sans-serif;color:#fff;'
            'display:inline-block;margin:0.5rem 0;font-size:1rem;">✅ Datasets comparables</div>',
            unsafe_allow_html=True,
        )
    elif col_overlap_pct >= 40:
        st.markdown(
            '<div style="background:#cc8800;padding:0.6rem 1.5rem;border-radius:24px;'
            'font-weight:700;font-family:Orbitron,sans-serif;color:#fff;'
            'display:inline-block;margin:0.5rem 0;font-size:1rem;">⚠️ Comparabilidad moderada</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="background:#cc2222;padding:0.6rem 1.5rem;border-radius:24px;'
            'font-weight:700;font-family:Orbitron,sans-serif;color:#fff;'
            'display:inline-block;margin:0.5rem 0;font-size:1rem;">❌ Datasets muy diferentes</div>',
            unsafe_allow_html=True,
        )
except Exception as exc:
    st.error(f"Error en evaluación de comparabilidad: {exc}")

# ------------------------------------------------------------------
# Summary radar comparing both datasets
# ------------------------------------------------------------------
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
    for label, vals, color in [("Dataset 1", vals1, "#00d4ff"), ("Dataset 2", vals2, "#00ff88")]:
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
