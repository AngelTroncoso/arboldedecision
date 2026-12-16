"""
app.py
Main entry point for the PACE Clinical Analysis Streamlit application.
"""

import streamlit as st
import os

# ------------------------------------------------------------------
# Page configuration — must be the first Streamlit call
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Análisis Clínico PACE",
    layout="wide",
    page_icon="🏥",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Inject custom CSS
# ------------------------------------------------------------------
_css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(_css_path):
    with open(_css_path, "r", encoding="utf-8") as _f:
        _css = _f.read()
    st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Clinical disclaimer
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="clinical-disclaimer">
        <strong>Aviso Legal:</strong> Este análisis es solo para fines educativos/investigación.
        No reemplaza el criterio médico profesional.
        Siempre consulte a un especialista de la salud para decisiones clínicas.
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# PACE framework overview header
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="pace-header">
        <h1>🏥 Análisis Clínico con Framework PACE</h1>
        <p>Plataforma de análisis de datos clínicos guiada por el framework de Google PACE —
           Planificar · Analizar · Construir · Ejecutar</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        """
        <div class="pace-step-card">
            <div class="step-icon">📋</div>
            <h3>1. Plan</h3>
            <p>Define el objetivo, carga datos clínicos y selecciona variables.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="pace-step-card">
            <div class="step-icon">🔍</div>
            <h3>2. Análisis</h3>
            <p>Explora distribuciones, correlaciones y calidad de los datos.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
        <div class="pace-step-card">
            <div class="step-icon">🔧</div>
            <h3>3. Construir</h3>
            <p>Entrena árboles de decisión, GBM y XGBoost con ajuste automático.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        """
        <div class="pace-step-card">
            <div class="step-icon">🚀</div>
            <h3>4. Ejecutar</h3>
            <p>Revisa resultados, interpreta el modelo y descarga el reporte.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# Session state initialization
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

for key, default in _defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ------------------------------------------------------------------
# Sidebar navigation hint
# ------------------------------------------------------------------
st.sidebar.image(
    "https://img.icons8.com/color/96/hospital.png",
    width=64,
)
st.sidebar.markdown("## 🏥 Análisis Clínico PACE")
st.sidebar.info(
    "Usa el menú de la izquierda para navegar por los pasos del framework PACE."
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Pasos del análisis:**
    1. 📋 Planificación
    2. 🔍 Análisis EDA
    3. 🔧 Construcción de modelos
    4. 🚀 Ejecución y resultados
    """
)

# ------------------------------------------------------------------
# Description
# ------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    ### ¿Qué hace esta plataforma?

    Esta aplicación te guía paso a paso por el análisis de datos clínicos utilizando el
    **framework PACE** de Google. Puedes cargar archivos en formato **CSV, Excel, TXT o PDF**
    y la plataforma te acompañará en:

    - 📊 **Exploración** de la calidad y estructura de tus datos
    - 🔎 **Análisis estadístico** con detección automática de variables clínicas
    - 🌳 **Modelado** con Árboles de Decisión, Bosques Aleatorios, GBM y XGBoost
    - 🎯 **Técnica del Codo** para seleccionar el número óptimo de estimadores
    - 📈 **Evaluación** completa del mejor modelo con métricas, SHAP y reporte descargable

    > Comienza cargando tus datos en la página **1 · Plan**.
    """
)
