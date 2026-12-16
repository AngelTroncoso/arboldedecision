"""
pages/1_Plan.py
PACE Step 1 — Planificación
"""

import os
import streamlit as st
import pandas as pd

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Plan — PACE Clínico",
    layout="wide",
    page_icon="📋",
)

# CSS
_css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(_css_path):
    with open(_css_path, "r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------
from utils.file_loader import load_file
from utils.preprocessing import get_data_quality_summary, auto_detect_problem_type

# ------------------------------------------------------------------
# Session state defaults (in case user lands here directly)
# ------------------------------------------------------------------
_defaults = {
    "uploaded_df": None,
    "target_col": None,
    "feature_cols": [],
    "problem_type": "classification",
    "clinical_context": "General",
    "models_trained": False,
    "best_model": None,
    "best_model_name": None,
    "preprocessor": None,
    "X_transformed": None,
    "y": None,
    "evaluation_results": None,
    "all_model_results": None,
    "elbow_n": None,
    "elbow_scores": None,
    "elbow_point": None,
    "feature_names_out": [],
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="pace-header">
        <h1>📋 Paso 1: PLANIFICACIÓN</h1>
        <p>Define el objetivo de tu análisis, carga los datos clínicos y configura las variables.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    > **¿Qué haremos aquí?** En la fase de *Plan* del framework PACE identificamos el problema
    > clínico, cargamos los datos y establecemos las variables de interés antes de explorar o modelar.
    """
)

# ------------------------------------------------------------------
# File upload
# ------------------------------------------------------------------
st.subheader("1. Cargar datos clínicos")

st.markdown(
    """
    <div class="recommendation-box">
        <strong>Recomendación:</strong> Use archivos CSV o Excel para mejores resultados.
        Los PDF solo son compatibles si contienen tablas estructuradas exportadas desde
        sistemas de información hospitalaria.
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Cargar datos clínicos",
    type=["csv", "xlsx", "xls", "txt", "pdf"],
    help="Formatos aceptados: CSV, Excel (.xlsx/.xls), texto (.txt), PDF con tablas.",
)

if uploaded_file is not None:
    with st.spinner("Cargando archivo…"):
        df, error_msg = load_file(uploaded_file)

    if error_msg:
        st.error(f"❌ Error al cargar el archivo: {error_msg}")
        if "PDF no contiene tablas" in str(error_msg):
            st.warning(
                "El PDF no contiene tablas estructuradas. "
                "Se recomienda usar formato CSV o Excel."
            )
    elif df is not None and not df.empty:
        st.session_state.uploaded_df = df
        st.success(f"✅ Archivo cargado correctamente: **{uploaded_file.name}** — "
                   f"{df.shape[0]:,} filas × {df.shape[1]} columnas")
    else:
        st.error("El archivo está vacío o no pudo procesarse.")

# ------------------------------------------------------------------
# If we have a dataframe, show details and configuration
# ------------------------------------------------------------------
df = st.session_state.uploaded_df

if df is not None:
    # --- Preview ---
    with st.expander("👁 Vista previa de los datos (primeras 10 filas)", expanded=True):
        st.dataframe(df.head(10), use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.write(f"**Dimensiones:** {df.shape[0]:,} filas × {df.shape[1]} columnas")
        with col_b:
            st.write("**Tipos de datos:**")
            st.dataframe(df.dtypes.rename("Tipo").reset_index().rename(columns={"index": "Columna"}),
                         use_container_width=True, height=200)

    # --- Data quality ---
    st.subheader("2. Calidad de datos")

    quality = get_data_quality_summary(df)

    cq1, cq2, cq3, cq4 = st.columns(4)
    cq1.metric("Filas totales", f"{quality['total_rows']:,}")
    cq2.metric("Columnas totales", f"{quality['total_cols']}")
    cq3.metric("% Completitud", f"{quality['pct_complete']:.1f}%")
    cq4.metric("Filas duplicadas", f"{quality['duplicate_rows']:,}")

    # Missing values per column
    missing_data = quality["missing_per_column"]
    cols_with_missing = {c: v for c, v in missing_data.items() if v > 0}
    if cols_with_missing:
        st.markdown("**Valores faltantes por columna:**")
        for col_name, miss_count in sorted(cols_with_missing.items(), key=lambda x: -x[1]):
            pct = miss_count / quality["total_rows"] * 100
            bar_color = "#E63946" if pct > 30 else "#F4A261" if pct > 10 else "#2EC4B6"
            st.markdown(
                f"""
                <div style="margin:4px 0; display:flex; align-items:center; gap:10px;">
                    <span style="min-width:180px; font-size:0.9rem;">{col_name}</span>
                    <div style="flex:1; background:#EEE; border-radius:4px; height:14px;">
                        <div style="width:{min(pct,100):.1f}%; background:{bar_color};
                                    border-radius:4px; height:14px;"></div>
                    </div>
                    <span style="font-size:0.85rem; color:#555;">{miss_count} ({pct:.1f}%)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.success("✅ No se detectaron valores faltantes en ninguna columna.")

    st.markdown(
        """
        <div class="recommendation-box">
            <strong>Recomendación:</strong> Si alguna columna tiene más del 30% de valores faltantes
            considera eliminarla o discutirla con el equipo clínico antes de modelar.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Target variable ---
    st.subheader("3. Variable objetivo")

    st.markdown(
        """
        <div class="recommendation-box">
            <strong>Recomendación:</strong> La variable objetivo debe representar el desenlace
            clínico que deseas predecir (diagnóstico, resultado de laboratorio, evento adverso, etc.).
        </div>
        """,
        unsafe_allow_html=True,
    )

    current_target = st.session_state.target_col
    target_index = list(df.columns).index(current_target) if current_target in df.columns else 0

    target_col = st.selectbox(
        "Selecciona la variable objetivo (columna a predecir):",
        options=list(df.columns),
        index=target_index,
        key="target_col_widget",
    )
    st.session_state.target_col = target_col

    # --- Feature columns ---
    st.subheader("4. Variables predictoras (características)")

    remaining_cols = [c for c in df.columns if c != target_col]
    default_features = (
        st.session_state.feature_cols
        if st.session_state.feature_cols and all(c in remaining_cols for c in st.session_state.feature_cols)
        else remaining_cols
    )

    feature_cols = st.multiselect(
        "Selecciona las características para el modelo:",
        options=remaining_cols,
        default=default_features,
        help="Se recomienda incluir todas las variables clínicas disponibles y luego refinar en el análisis.",
    )
    st.session_state.feature_cols = feature_cols

    if not feature_cols:
        st.warning("⚠️ Debes seleccionar al menos una característica.")

    # --- Problem type ---
    st.subheader("5. Tipo de problema")

    detected_type = auto_detect_problem_type(df[target_col])
    st.info(
        f"🔍 **Tipo detectado automáticamente:** {'Clasificación' if detected_type == 'classification' else 'Regresión'} — "
        f"basado en la columna **{target_col}** "
        f"({'categórica o pocos valores únicos' if detected_type == 'classification' else 'numérica continua'})"
    )

    problem_type_display = st.radio(
        "Confirma o cambia el tipo de problema:",
        options=["Clasificación", "Regresión"],
        index=0 if detected_type == "classification" else 1,
        horizontal=True,
    )
    st.session_state.problem_type = "classification" if problem_type_display == "Clasificación" else "regression"

    st.markdown(
        """
        <div class="recommendation-box">
            <strong>Recomendación:</strong>
            Use <em>Clasificación</em> para predecir categorías (diagnóstico positivo/negativo,
            estadio de enfermedad) y <em>Regresión</em> para valores continuos (glucosa, presión
            arterial, dosis de medicamento).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Clinical context ---
    st.subheader("6. Contexto clínico")

    context_options = ["General", "Oncología", "Cardiología", "Diabetes", "Neurología", "Otra"]
    current_context = st.session_state.clinical_context
    ctx_index = context_options.index(current_context) if current_context in context_options else 0

    clinical_context = st.selectbox(
        "Especialidad o contexto clínico del análisis:",
        options=context_options,
        index=ctx_index,
    )
    st.session_state.clinical_context = clinical_context

    st.info(
        f"💊 Contexto seleccionado: **{clinical_context}** — "
        "Esto ajustará las interpretaciones clínicas en los pasos siguientes."
    )

    # --- Advance button ---
    st.markdown("---")
    if st.button("✅ Avanzar al Análisis →", type="primary", disabled=not bool(feature_cols)):
        if not feature_cols:
            st.error("Por favor selecciona al menos una característica.")
        else:
            st.success(
                f"**Configuración guardada correctamente:**\n\n"
                f"- 📊 Datos: {df.shape[0]:,} filas × {df.shape[1]} columnas\n"
                f"- 🎯 Variable objetivo: **{target_col}**\n"
                f"- 🔢 Características seleccionadas: {len(feature_cols)}\n"
                f"- 📐 Tipo de problema: **{problem_type_display}**\n"
                f"- 🏥 Contexto clínico: **{clinical_context}**\n\n"
                "Navega a **2 · Análisis** en el menú lateral para continuar."
            )

else:
    st.info(
        "👆 Carga un archivo de datos clínicos arriba para comenzar el análisis. "
        "Formatos soportados: CSV, Excel, TXT, PDF."
    )
