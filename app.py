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
# Hero section (Improvement #1B)
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <svg xmlns="http://www.w3.org/2000/svg" width="80" height="80" viewBox="0 0 80 80">
            <path d="M20 10 Q40 20 60 10 Q40 30 20 30 Q40 40 60 30 Q40 50 20 50 Q40 60 60 50 Q40 70 20 70"
                  fill="none" stroke="#00d4ff" stroke-width="3"/>
            <path d="M60 10 Q40 20 20 10 Q40 30 60 30 Q40 40 20 30 Q40 50 60 50 Q40 60 20 50 Q40 70 60 70"
                  fill="none" stroke="#00ff88" stroke-width="3"/>
            <circle cx="20" cy="10" r="4" fill="#00d4ff"/>
            <circle cx="60" cy="10" r="4" fill="#00ff88"/>
            <circle cx="20" cy="30" r="4" fill="#00d4ff"/>
            <circle cx="60" cy="30" r="4" fill="#00ff88"/>
            <circle cx="20" cy="50" r="4" fill="#00d4ff"/>
            <circle cx="60" cy="50" r="4" fill="#00ff88"/>
            <circle cx="20" cy="70" r="4" fill="#00d4ff"/>
            <circle cx="60" cy="70" r="4" fill="#00ff88"/>
        </svg>
        <h1>PACE Clinical Analysis</h1>
        <p>Plataforma de Análisis Clínico con Inteligencia Artificial</p>
        <div class="pace-steps-row">
            <div class="pace-step-wrapper">
                <div class="pace-step active">1</div>
                <div class="pace-step-label">Plan</div>
            </div>
            <div class="pace-step-wrapper">
                <div class="pace-step">2</div>
                <div class="pace-step-label">Analyze</div>
            </div>
            <div class="pace-step-wrapper">
                <div class="pace-step">3</div>
                <div class="pace-step-label">Construct</div>
            </div>
            <div class="pace-step-wrapper">
                <div class="pace-step">4</div>
                <div class="pace-step-label">Execute</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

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
    "best_score": None,
    "preprocessor": None,
    "X_transformed": None,
    "y": None,
    "evaluation_results": None,
    "all_model_results": None,
    "elbow_n": None,
    "elbow_scores": None,
    "elbow_point": None,
    "feature_names_out": [],
    "last_individual_prediction": None,
}

for key, default in _defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ------------------------------------------------------------------
# Landing dashboard — 4 metric cards (Improvement #2)
# ------------------------------------------------------------------
st.subheader("📊 Panel de Control")

_best_score = st.session_state.get("best_score", None)
_score_display = f"{_best_score*100:.1f}%" if _best_score is not None else "Pendiente"

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(
        """
        <div class="metric-card" title="Modelos de machine learning disponibles para entrenamiento">
            <div class="metric-value">4</div>
            <div class="metric-label">Modelos disponibles</div>
            <div class="metric-sublabel">DecTree · RF · XGBoost · GBM</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m2:
    st.markdown(
        """
        <div class="metric-card" title="Formatos de archivo soportados para carga de datos">
            <div class="metric-value">5</div>
            <div class="metric-label">Formatos soportados</div>
            <div class="metric-sublabel">Excel · CSV · PDF · XLS · TXT</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m3:
    st.markdown(
        """
        <div class="metric-card" title="Pasos del framework PACE de Google">
            <div class="metric-value">4</div>
            <div class="metric-label">Pasos PACE</div>
            <div class="metric-sublabel">Plan · Analyze · Construct · Execute</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m4:
    st.markdown(
        """
        <div class="metric-card" title="Estado actual de la plataforma">
            <div class="metric-value" style="color:#00ff88;">⚡</div>
            <div class="metric-label">Estado</div>
            <div class="metric-sublabel" style="color:#00ff88;">Listo</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# Quick-start guide
# ------------------------------------------------------------------
st.markdown(
    """
    <div style="margin: 1.5rem 0;">
        <h3 style="color: #00d4ff; font-family: 'Orbitron', sans-serif; font-size: 1rem; letter-spacing: 1px;">
            🚀 GUÍA RÁPIDA
        </h3>
        <div class="quickstart-step">📁 &nbsp;<strong>Paso 1:</strong>&nbsp; Carga tu dataset clínico</div>
        <div class="quickstart-step">🔍 &nbsp;<strong>Paso 2:</strong>&nbsp; Explora y analiza los datos</div>
        <div class="quickstart-step">🏗️ &nbsp;<strong>Paso 3:</strong>&nbsp; Construye y compara modelos</div>
        <div class="quickstart-step">🚀 &nbsp;<strong>Paso 4:</strong>&nbsp; Ejecuta predicciones y exporta</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# "Datos cargados" banner (Improvement #2)
# ------------------------------------------------------------------
_df_loaded = st.session_state.get("uploaded_df")
if _df_loaded is not None:
    st.markdown(
        f"""
        <div style="background:rgba(0,255,136,0.08);border:1px solid rgba(0,255,136,0.4);
                    border-radius:12px;padding:1rem 1.5rem;margin:1rem 0;display:flex;
                    align-items:center;gap:1rem;">
            <span style="font-size:1.8rem;">✅</span>
            <div>
                <div style="color:#00ff88;font-weight:700;font-family:'Orbitron',sans-serif;
                            font-size:0.95rem;letter-spacing:1px;">DATOS CARGADOS</div>
                <div style="color:#8892a4;font-size:0.85rem;margin-top:0.25rem;">
                    {_df_loaded.shape[0]:,} filas &nbsp;×&nbsp; {_df_loaded.shape[1]} columnas &nbsp;|&nbsp;
                    {_df_loaded.select_dtypes(include='number').shape[1]} columnas numéricas &nbsp;|&nbsp;
                    {_df_loaded.isnull().sum().sum()} valores faltantes totales
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# PACE framework overview cards
# ------------------------------------------------------------------
st.markdown("---")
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
# Sidebar navigation hint
# ------------------------------------------------------------------
st.sidebar.markdown("## 🏥 PACE Clínico")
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
    5. 📊 Comparar datasets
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
