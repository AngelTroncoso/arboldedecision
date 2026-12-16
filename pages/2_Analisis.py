"""
pages/2_Analisis.py
PACE Step 2 — Análisis Exploratorio de Datos
"""

import os
import streamlit as st
import pandas as pd
import numpy as np

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Análisis EDA — PACE Clínico",
    layout="wide",
    page_icon="🔍",
)

_css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(_css_path):
    with open(_css_path, "r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Guard
# ------------------------------------------------------------------
if st.session_state.get("uploaded_df") is None:
    st.warning("⚠️ Primero carga datos en la página **1 · Plan**.")
    st.stop()

# ------------------------------------------------------------------
# Imports (after guard so errors are visible)
# ------------------------------------------------------------------
from utils.preprocessing import detect_clinical_columns
from utils.visualizations import (
    plot_distribution,
    plot_correlation_heatmap,
    plot_correlation_heatmap_plotly,
    plot_missing_heatmap,
    plot_class_balance,
    plot_feature_importance,
    plot_3d_scatter,
    plot_histogram_plotly,
)

df: pd.DataFrame = st.session_state.uploaded_df
target_col: str = st.session_state.get("target_col", "")
problem_type: str = st.session_state.get("problem_type", "classification")
clinical_context: str = st.session_state.get("clinical_context", "General")

# ------------------------------------------------------------------
# Improvement #1 — PACE step indicator (step 2 active)
# ------------------------------------------------------------------
st.markdown(
    """
    <div style="display:flex;justify-content:center;gap:2rem;margin:1rem 0 1.5rem;flex-wrap:wrap;">
        <div style="display:flex;flex-direction:column;align-items:center;">
            <div style="width:48px;height:48px;border-radius:50%;border:2px solid #00d4ff;color:#00d4ff;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;">1</div>
            <div style="font-size:0.75rem;color:#8892a4;margin-top:0.4rem;font-family:'Inter',sans-serif;">Plan</div>
        </div>
        <div style="display:flex;flex-direction:column;align-items:center;">
            <div style="width:48px;height:48px;border-radius:50%;background:#00d4ff;color:#0a0e1a;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;
                        box-shadow:0 0 16px #00d4ff;">2</div>
            <div style="font-size:0.75rem;color:#00d4ff;margin-top:0.4rem;font-family:'Inter',sans-serif;">Análisis</div>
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
        <h1>🔍 Paso 2: ANÁLISIS EXPLORATORIO</h1>
        <p>Explora la estructura, distribuciones, correlaciones y calidad de los datos clínicos.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 1. Statistical summary
# ------------------------------------------------------------------
st.subheader("1. Resumen estadístico")
st.dataframe(df.describe(include="all").T, use_container_width=True)

st.markdown(
    """
    <div class="insight-box">
        <div class="insight-title">💡 PACE Insight — Resumen estadístico</div>
        Revisa la media, desviación estándar y percentiles de cada variable numérica.
        Valores con alta dispersión (std/mean &gt; 1) o rangos extremos pueden indicar
        errores de captura o valores atípicos clínicos relevantes.
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 2. Distribution plots — Improvement #3: use Plotly histogram
# ------------------------------------------------------------------
st.subheader("2. Distribuciones de variables numéricas")

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if target_col in numeric_cols and problem_type == "classification":
    numeric_cols = [c for c in numeric_cols if c != target_col]

if numeric_cols:
    # Improvement #3: show Plotly interactive histogram for first numeric col
    first_col = numeric_cols[0]
    try:
        fig_hist_plotly = plot_histogram_plotly(df, first_col)
        st.plotly_chart(fig_hist_plotly, use_container_width=True)
    except Exception as exc:
        st.error(f"No se pudo graficar histograma interactivo: {exc}")

    # Remaining columns in 2-column grid
    for i in range(0, len(numeric_cols), 2):
        cols = st.columns(2)
        for j, col_name in enumerate(numeric_cols[i: i + 2]):
            with cols[j]:
                try:
                    fig = plot_distribution(df[col_name], title=f"Distribución — {col_name}")
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as exc:
                    st.error(f"No se pudo graficar {col_name}: {exc}")
else:
    st.info("No se encontraron columnas numéricas para graficar distribuciones.")

st.markdown(
    """
    <div class="insight-box">
        <div class="insight-title">💡 PACE Insight — Distribuciones</div>
        Distribuciones asimétricas (sesgo) son comunes en datos clínicos (glucosa, creatinina).
        Una transformación logarítmica puede mejorar el rendimiento de algunos modelos en regresión.
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 3. Correlation heatmap — Improvement #3: use Plotly interactive version
# ------------------------------------------------------------------
st.subheader("3. Mapa de correlaciones")

try:
    fig_corr = plot_correlation_heatmap_plotly(df)
    st.plotly_chart(fig_corr, use_container_width=True)
except Exception as exc:
    st.error(f"Error generando mapa de correlaciones: {exc}")

# Improvement #5 — AI narrative for correlations
try:
    corr_matrix = df.select_dtypes(include="number").corr()
    if corr_matrix.shape[0] > 1:
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        stacked = upper.stack()
        if len(stacked) > 0:
            abs_stacked = stacked.abs()
            max_corr_idx = abs_stacked.idxmax()
            max_val = stacked.loc[max_corr_idx]
            abs_val = abs(max_val)
            if abs_val > 0.8:
                severity_msg = "Esto indica posible multicolinealidad, considera eliminar una de estas variables."
            elif abs_val > 0.5:
                severity_msg = "Existe una relación moderada entre estas variables."
            else:
                severity_msg = "Las variables muestran baja correlación lineal."
            narrative_corr = (
                f"🤖 La correlación más alta es entre **{max_corr_idx[0]}** y **{max_corr_idx[1]}** "
                f"con r={max_val:.3f}. {severity_msg}"
            )
            st.info(narrative_corr)
except Exception:
    pass

st.markdown(
    """
    <div class="insight-box">
        <div class="insight-title">💡 PACE Insight — Correlaciones</div>
        Correlaciones &gt; 0.85 entre dos características sugieren multicolinealidad.
        Considera eliminar una de las variables correlacionadas para simplificar el modelo
        sin perder poder predictivo.
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 4. Missing value heatmap
# ------------------------------------------------------------------
st.subheader("4. Patrón de valores faltantes")

try:
    fig_miss = plot_missing_heatmap(df)
    st.pyplot(fig_miss)
except Exception as exc:
    st.error(f"Error generando mapa de valores faltantes: {exc}")

# Improvement #5 — AI narrative for missing values
try:
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        total_missing = int(missing_cols.sum())
        total_cells = df.shape[0] * df.shape[1]
        pct_missing = total_missing / max(total_cells, 1) * 100
        top_missing = missing_cols.nlargest(3).index.tolist()
        # Recommend imputation method based on dominant dtype
        num_missing_cols = [c for c in missing_cols.index if pd.api.types.is_numeric_dtype(df[c])]
        cat_missing_cols = [c for c in missing_cols.index if not pd.api.types.is_numeric_dtype(df[c])]
        if len(num_missing_cols) >= len(cat_missing_cols):
            impute_method = "mediana"
        else:
            impute_method = "moda"
        narrative_missing = (
            f"🤖 Se detectaron **{total_missing}** valores faltantes en **{len(missing_cols)}** columnas "
            f"(**{pct_missing:.1f}%** del total). "
            f"Las columnas más afectadas son: {', '.join(top_missing)}. "
            f"Se recomienda imputación con **{impute_method}** "
            f"({'numérica' if impute_method == 'mediana' else 'categórica'})."
        )
        st.info(narrative_missing)
    else:
        st.info("🤖 No se detectaron valores faltantes en el dataset. La completitud es del 100%.")
except Exception:
    pass

st.markdown(
    """
    <div class="insight-box">
        <div class="insight-title">💡 PACE Insight — Valores faltantes</div>
        Si los valores faltantes son <strong>sistemáticos</strong> (aparecen siempre en las mismas
        filas), puede indicar un sesgo de selección o un problema en el sistema de registro.
        La imputación por mediana (que aplicamos en el paso de construcción) es robusta a valores atípicos.
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 5. Class balance (classification only)
# ------------------------------------------------------------------
if problem_type == "classification" and target_col and target_col in df.columns:
    st.subheader("5. Balance de clases")
    try:
        fig_bal = plot_class_balance(df[target_col])
        st.plotly_chart(fig_bal, use_container_width=True)

        counts = df[target_col].value_counts()
        min_pct = counts.min() / counts.sum() * 100
        if min_pct < 20:
            st.warning(
                f"⚠️ Clase minoritaria representa solo el **{min_pct:.1f}%** del total. "
                "Esto puede afectar el rendimiento. Considera técnicas de balanceo (SMOTE, pesos de clase)."
            )
        else:
            st.success("✅ Las clases están razonablemente balanceadas.")
    except Exception as exc:
        st.error(f"Error en balance de clases: {exc}")

    st.markdown(
        """
        <div class="insight-box">
            <div class="insight-title">💡 PACE Insight — Balance de clases</div>
            Los modelos basados en árboles (Random Forest, XGBoost) tienen el parámetro
            <code>class_weight='balanced'</code> o <code>scale_pos_weight</code> para
            manejar desbalance. Esta plataforma los configura automáticamente.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# 6. Outlier detection — Improvement #5 AI narrative
# ------------------------------------------------------------------
st.subheader("6. Detección de valores atípicos (IQR)")

outlier_summary = {}
for col_name in numeric_cols:
    series = df[col_name].dropna()
    if len(series) < 4:
        continue
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((series < lower) | (series > upper)).sum())
    if n_out > 0:
        outlier_summary[col_name] = n_out

if outlier_summary:
    for col_name, n_out in sorted(outlier_summary.items(), key=lambda x: -x[1]):
        pct = n_out / len(df) * 100
        severity = "🔴" if pct > 10 else "🟡"
        st.warning(
            f"{severity} **{col_name}**: {n_out} valores atípicos ({pct:.1f}% del total)"
        )
    # Improvement #5 — outlier AI narrative
    try:
        total_outliers = sum(outlier_summary.values())
        pct_total = total_outliers / max(len(df), 1) * 100
        if pct_total > 5:
            outlier_recommendation = "Se recomienda revisar estos registros antes del modelado."
        else:
            outlier_recommendation = "El impacto en el modelado es bajo."
        narrative_outlier = (
            f"🤖 Se identificaron **{total_outliers}** outliers en **{len(outlier_summary)}** columnas "
            f"usando el método IQR. Representan el **{pct_total:.1f}%** del dataset. "
            f"{outlier_recommendation}"
        )
        st.info(narrative_outlier)
    except Exception:
        pass
else:
    st.success("✅ No se detectaron valores atípicos significativos con el método IQR.")

st.markdown(
    """
    <div class="insight-box">
        <div class="insight-title">💡 PACE Insight — Valores atípicos</div>
        En datos clínicos, un valor atípico puede ser un error de captura o un hallazgo
        clínicamente relevante (por ejemplo, una glucosa de 600 mg/dL). Siempre valida
        con el equipo clínico antes de eliminar filas con valores extremos.
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 7. 3D Scatter — Improvement #3: show when feature importances available
# ------------------------------------------------------------------
feature_importances_avail = st.session_state.get("feature_names_out") and st.session_state.get("all_model_results")

if feature_importances_avail:
    st.subheader("7. Visualización 3D — Top Características")
    try:
        from utils.models import get_feature_importances
        all_results = st.session_state.get("all_model_results", {})
        fi_model = None
        for mname in ["Bosque Aleatorio", "XGBoost", "GBM"]:
            if mname in all_results and all_results[mname].get("model") is not None:
                fi_model = all_results[mname]["model"]
                break
        if fi_model is None and all_results:
            fi_model = list(all_results.values())[0].get("model")

        if fi_model is not None and target_col:
            feature_names_out = st.session_state.get("feature_names_out", [])
            fi_df = get_feature_importances(fi_model, feature_names_out)
            fig_3d = plot_3d_scatter(df, fi_df, target_col)
            if fig_3d is not None:
                st.plotly_chart(fig_3d, use_container_width=True)
    except Exception as exc:
        st.error(f"No se pudo generar el gráfico 3D: {exc}")

# ------------------------------------------------------------------
# 8. Mutual information feature pre-screen
# ------------------------------------------------------------------
st.subheader("8. Pre-selección de características (Información Mutua)")

feature_cols = st.session_state.get("feature_cols", [])
if feature_cols and target_col and target_col in df.columns:
    try:
        from sklearn.feature_selection import (
            mutual_info_classif, mutual_info_regression
        )
        from sklearn.impute import SimpleImputer

        X_mi = df[feature_cols].copy()
        for c in X_mi.select_dtypes(include="object").columns:
            X_mi[c] = X_mi[c].astype("category").cat.codes
        imp = SimpleImputer(strategy="median")
        X_mi_arr = imp.fit_transform(X_mi)
        y_mi = df[target_col]

        if problem_type == "classification":
            if y_mi.dtype == object:
                y_mi = y_mi.astype("category").cat.codes
            mi_scores = mutual_info_classif(X_mi_arr, y_mi, random_state=42)
        else:
            if y_mi.dtype == object:
                y_mi = y_mi.astype("category").cat.codes
            mi_scores = mutual_info_regression(X_mi_arr, y_mi, random_state=42)

        mi_df = pd.DataFrame({"feature": feature_cols, "importance": mi_scores})
        mi_df = mi_df.sort_values("importance", ascending=False).reset_index(drop=True)

        fig_mi = plot_feature_importance(mi_df, title="Información Mutua con la Variable Objetivo")
        st.plotly_chart(fig_mi, use_container_width=True)

        st.info(
            "ℹ️ Las características con información mutua más alta tienen mayor relación "
            "estadística con la variable objetivo. Las de valor 0 pueden no aportar al modelo."
        )
    except Exception as exc:
        st.error(f"No se pudo calcular información mutua: {exc}")
else:
    st.info("Configura la variable objetivo y características en el Paso 1 para ver este análisis.")

# ------------------------------------------------------------------
# 9. Clinical column detection
# ------------------------------------------------------------------
st.subheader("9. Detección de columnas clínicas")

try:
    clinical_cols = detect_clinical_columns(df)

    if clinical_cols["lab_values"]:
        st.info(
            f"🧪 **Valores de laboratorio detectados:** {', '.join(clinical_cols['lab_values'])}"
        )
    if clinical_cols["vital_signs"]:
        st.info(
            f"❤️ **Signos vitales detectados:** {', '.join(clinical_cols['vital_signs'])}"
        )
    if clinical_cols["diagnosis_codes"]:
        st.info(
            f"📋 **Códigos diagnósticos detectados:** {', '.join(clinical_cols['diagnosis_codes'])}"
        )

    total_detected = sum(len(v) for v in clinical_cols.values())
    if total_detected == 0:
        st.info(
            "ℹ️ No se detectaron automáticamente columnas clínicas. "
            "Esto es normal si los nombres de columnas están en otro idioma o formato."
        )
    else:
        ctx_msg = {
            "Oncología": "marcadores tumorales (CEA, CA-125) y conteos sanguíneos",
            "Cardiología": "presión arterial, frecuencia cardíaca y enzimas cardíacas",
            "Diabetes": "glucosa, HbA1c e insulina",
            "Neurología": "biomarcadores neurológicos y escalas de evaluación cognitiva",
        }.get(clinical_context, "parámetros clínicos relevantes")

        st.success(
            f"✅ Contexto **{clinical_context}**: Se recomienda prestar especial atención a {ctx_msg}."
        )
except Exception as exc:
    st.error(f"Error en detección clínica: {exc}")

st.markdown(
    """
    <div class="insight-box">
        <div class="insight-title">💡 PACE Insight — Columnas clínicas</div>
        La detección automática de columnas clínicas permite contextualizar los resultados
        del modelo. Las interpretaciones en el Paso 4 usarán esta información para generar
        recomendaciones clínicas más relevantes.
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Advance button
# ------------------------------------------------------------------
st.markdown("---")
if st.button("✅ Avanzar a Construir →", type="primary"):
    st.success(
        "Análisis exploratorio completado. "
        "Navega a **3 · Construir** en el menú lateral para entrenar los modelos."
    )
