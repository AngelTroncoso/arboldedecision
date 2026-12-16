"""
pages/1_Plan.py
PACE Step 1 — Planificación
"""

import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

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
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ------------------------------------------------------------------
# Improvement #1 — PACE step indicator (step 1 active)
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
            <div style="width:48px;height:48px;border-radius:50%;border:2px solid #00d4ff;color:#00d4ff;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;">2</div>
            <div style="font-size:0.75rem;color:#8892a4;margin-top:0.4rem;font-family:'Inter',sans-serif;">Análisis</div>
        </div>
        <div style="display:flex;flex-direction:column;align-items:center;">
            <div style="width:48px;height:48px;border-radius:50%;border:2px solid #00d4ff;color:#00d4ff;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;">3</div>
            <div style="font-size:0.75rem;color:#8892a4;margin-top:0.4rem;font-family:'Inter',sans-serif;">Construir</div>
        </div>
        <div style="display:flex;flex-direction:column;align-items:center;">
            <div style="width:48px;height:48px;border-radius:50%;border:2px solid #00d4ff;color:#00d4ff;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;">4</div>
            <div style="font-size:0.75rem;color:#8892a4;margin-top:0.4rem;font-family:'Inter',sans-serif;">Ejecutar</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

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
        df_loaded, error_msg = load_file(uploaded_file)

    if error_msg:
        st.error(f"❌ Error al cargar el archivo: {error_msg}")
        if "PDF no contiene tablas" in str(error_msg):
            st.warning(
                "El PDF no contiene tablas estructuradas. "
                "Se recomienda usar formato CSV o Excel."
            )
    elif df_loaded is not None and not df_loaded.empty:
        st.session_state.uploaded_df = df_loaded
        st.success(
            f"✅ Archivo cargado correctamente: **{uploaded_file.name}** — "
            f"{df_loaded.shape[0]:,} filas × {df_loaded.shape[1]} columnas"
        )

        # Improvement #12 — toast notification after successful upload
        st.toast(
            f"✅ Archivo cargado: {uploaded_file.name} | "
            f"{df_loaded.shape[0]} filas × {df_loaded.shape[1]} columnas",
            icon="📁",
        )

        # ------------------------------------------------------------------
        # Improvement #4 — Styled file card
        # ------------------------------------------------------------------
        file_size_bytes = uploaded_file.size if hasattr(uploaded_file, "size") else 0
        if file_size_bytes >= 1024 * 1024:
            size_str = f"{file_size_bytes / (1024*1024):.2f} MB"
        else:
            size_str = f"{file_size_bytes / 1024:.1f} KB"

        # Detect encoding hint
        try:
            import chardet
            uploaded_file.seek(0)
            raw = uploaded_file.read(4096)
            detected = chardet.detect(raw)
            encoding_str = detected.get("encoding", "UTF-8") or "UTF-8"
            uploaded_file.seek(0)
        except Exception:
            encoding_str = "UTF-8"

        st.markdown(
            f"""
            <div class="file-card">
                <svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 24 24"
                     fill="none" stroke="#00d4ff" stroke-width="2">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                    <polyline points="14 2 14 8 20 8"/>
                </svg>
                <div class="file-card-info">
                    <h4>{uploaded_file.name}</h4>
                    <p>📦 Tamaño: {size_str} &nbsp;|&nbsp;
                       📐 Dimensiones: {df_loaded.shape[0]:,} filas × {df_loaded.shape[1]} columnas &nbsp;|&nbsp;
                       🔤 Codificación detectada: {encoding_str}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ------------------------------------------------------------------
        # Improvement #4 — Data Quality Radar Chart
        # ------------------------------------------------------------------
        st.subheader("📊 Radar de Calidad del Dataset")

        try:
            # Dimension 1: Completitud — % non-null values
            completitud = df_loaded.notna().mean().mean() * 100

            # Dimension 2: Unicidad — % non-duplicate rows
            unicidad = min(df_loaded.drop_duplicates().shape[0] / max(len(df_loaded), 1) * 100, 100.0)

            # Dimension 3: Consistencia — % numeric cols with no mixed types
            numeric_cols_count = len(df_loaded.select_dtypes(include="number").columns)
            consistencia = (numeric_cols_count / max(df_loaded.shape[1], 1)) * 100

            # Dimension 4: Validez — % cols with no all-null
            validez = sum(1 for c in df_loaded.columns if df_loaded[c].notna().any()) / max(df_loaded.shape[1], 1) * 100

            # Dimension 5: Estructura — 100 if >2 cols AND >10 rows, else 50
            estructura = 100.0 if (df_loaded.shape[1] > 2 and df_loaded.shape[0] > 10) else 50.0

            dims = ["Completitud", "Unicidad", "Consistencia", "Validez", "Estructura"]
            values = [completitud, unicidad, consistencia, validez, estructura]
            values_closed = values + [values[0]]

            fig_radar = go.Figure(data=go.Scatterpolar(
                r=values_closed,
                theta=dims + [dims[0]],
                fill="toself",
                fillcolor="rgba(0,212,255,0.15)",
                line=dict(color="#00d4ff", width=2),
                name="Calidad",
            ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(255,255,255,0.1)"),
                    angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                    bgcolor="rgba(13,18,36,0.9)",
                ),
                template="plotly_dark",
                title="Perfil de Calidad del Dataset",
                margin=dict(t=60, b=40, l=40, r=40),
                height=400,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

            # Overall quality score
            overall_quality = sum(values) / len(values)

            # SVG circle progress ring
            radius = 45
            circumference = 2 * 3.14159 * radius
            dash_offset = circumference * (1 - overall_quality / 100)
            ring_color = "#00ff88" if overall_quality >= 70 else "#ffaa00" if overall_quality >= 50 else "#ff4444"

            st.markdown(
                f"""
                <div style="text-align:center; margin: 1rem 0;">
                    <svg width="120" height="120" viewBox="0 0 120 120">
                        <circle cx="60" cy="60" r="{radius}" fill="none"
                                stroke="rgba(255,255,255,0.1)" stroke-width="8"/>
                        <circle cx="60" cy="60" r="{radius}" fill="none"
                                stroke="{ring_color}" stroke-width="8"
                                stroke-dasharray="{circumference:.1f}"
                                stroke-dashoffset="{dash_offset:.1f}"
                                stroke-linecap="round"
                                transform="rotate(-90 60 60)"/>
                        <text x="60" y="55" text-anchor="middle"
                              font-family="Orbitron,sans-serif" font-size="16"
                              fill="{ring_color}" font-weight="700">{overall_quality:.0f}%</text>
                        <text x="60" y="72" text-anchor="middle"
                              font-family="Inter,sans-serif" font-size="9"
                              fill="#8892a4">Calidad</text>
                    </svg>
                    <p style="color:#8892a4; font-size:0.85rem; margin-top:0.5rem;">
                        Puntuación global del dataset
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.warning(f"No se pudo generar el radar de calidad: {exc}")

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
            bar_color = "#ff4444" if pct > 30 else "#ffaa00" if pct > 10 else "#00ff88"
            st.markdown(
                f"""
                <div style="margin:4px 0; display:flex; align-items:center; gap:10px;">
                    <span style="min-width:180px; font-size:0.9rem; color:#e8f4fd;">{col_name}</span>
                    <div style="flex:1; background:rgba(255,255,255,0.08); border-radius:4px; height:14px;">
                        <div style="width:{min(pct,100):.1f}%; background:{bar_color};
                                    border-radius:4px; height:14px;"></div>
                    </div>
                    <span style="font-size:0.85rem; color:#8892a4;">{miss_count} ({pct:.1f}%)</span>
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
