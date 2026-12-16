"""
pages/4_Ejecutar.py
PACE Step 4 — Ejecución y Resultados
"""

import os
import io
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Ejecutar — PACE Clínico",
    layout="wide",
    page_icon="🚀",
)

_css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(_css_path):
    with open(_css_path, "r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Guard
# ------------------------------------------------------------------
if st.session_state.get("best_model") is None:
    st.warning("⚠️ Primero entrena los modelos en la página **3 · Construir**.")
    st.stop()

# ------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------
import plotly.graph_objects as go
from utils.models import get_feature_importances, evaluate_model
from utils.visualizations import (
    plot_roc_curve,
    plot_residuals,
    plot_elbow_curve,
    plot_feature_importance,
    plot_shap_bar,
)
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------
# Local variables
# ------------------------------------------------------------------
best_model = st.session_state.best_model
best_model_name: str = st.session_state.get("best_model_name", "Mejor Modelo")
problem_type: str = st.session_state.get("problem_type", "classification")
X = st.session_state.get("X_transformed")
y = st.session_state.get("y")
target_col: str = st.session_state.get("target_col", "")
feature_cols: list = st.session_state.get("feature_cols", [])
feature_names_out: list = st.session_state.get("feature_names_out", feature_cols)
eval_results: dict = st.session_state.get("evaluation_results", {}) or {}
clinical_context: str = st.session_state.get("clinical_context", "General")
elbow_n = st.session_state.get("elbow_n")
elbow_scores = st.session_state.get("elbow_scores")
elbow_point = st.session_state.get("elbow_point")
df: pd.DataFrame = st.session_state.get("uploaded_df")

# Rebuild test split
try:
    if problem_type == "classification":
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except Exception:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
except Exception as exc:
    st.error(f"Error al reconstruir el conjunto de prueba: {exc}")
    st.stop()

# ------------------------------------------------------------------
# Header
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
st.markdown(
    """
    <div class="pace-header">
        <h1>🚀 Paso 4: EJECUCIÓN Y RESULTADOS</h1>
        <p>Reporte completo del mejor modelo, interpretabilidad SHAP y recomendaciones clínicas.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 1. Full performance report
# ------------------------------------------------------------------
st.subheader(f"1. Reporte de Rendimiento — {best_model_name}")

metric_names_es = {
    "accuracy": "Exactitud", "precision": "Precisión", "recall": "Recall",
    "f1": "F1-Score", "roc_auc": "AUC-ROC",
    "mae": "MAE", "rmse": "RMSE", "r2": "R²", "adj_r2": "R² Ajustado",
}

_metric_help = {
    "accuracy": "Porcentaje de predicciones correctas sobre el total",
    "precision": "De los casos predichos positivos, cuántos son realmente positivos.",
    "recall": "De todos los casos positivos reales, cuántos fueron detectados.",
    "f1": "Media armónica entre precisión y recall. Útil cuando las clases están desbalanceadas",
    "roc_auc": "Área bajo la curva ROC. 1.0 = perfecto, 0.5 = aleatorio",
    "mae": "Error absoluto medio entre predicciones y valores reales.",
    "rmse": "Error cuadrático medio. Mismas unidades que la variable objetivo",
    "r2": "Coeficiente de determinación. Proporción de varianza explicada por el modelo",
    "adj_r2": "R² ajustado por el número de predictores.",
}

if eval_results and "error" not in eval_results:
    metric_cols = st.columns(min(len(eval_results), 5))
    for i, (k, v) in enumerate(eval_results.items()):
        col_idx = i % len(metric_cols)
        metric_cols[col_idx].metric(
            label=metric_names_es.get(k, k),
            value=f"{v:.4f}" if isinstance(v, float) else str(v),
            help=_metric_help.get(k),
        )
else:
    with st.spinner("Evaluando modelo en conjunto de prueba…"):
        try:
            all_results = st.session_state.get("all_model_results", {})
            best_res = all_results.get(best_model_name, {})
            y_test_eval = y_test

            if best_model_name == "XGBoost" and problem_type == "classification":
                le = best_res.get("label_encoder")
                if le is not None:
                    known = set(le.classes_)
                    y_test_eval = y_test.map(lambda v: le.transform([v])[0] if v in known else -1)

            eval_results = evaluate_model(best_model, X_test, y_test_eval, problem_type)
            st.session_state.evaluation_results = eval_results

            metric_cols = st.columns(min(len(eval_results), 5))
            for i, (k, v) in enumerate(eval_results.items()):
                col_idx = i % len(metric_cols)
                metric_cols[col_idx].metric(
                    label=metric_names_es.get(k, k),
                    value=f"{v:.4f}" if isinstance(v, float) else str(v),
                    help=_metric_help.get(k),
                )
        except Exception as exc:
            st.error(f"Error al evaluar el modelo: {exc}")

# ------------------------------------------------------------------
# 2. ROC curve or residuals
# ------------------------------------------------------------------
st.subheader("2. Curva ROC / Residuales")

try:
    if problem_type == "classification" and hasattr(best_model, "predict_proba"):
        y_proba = best_model.predict_proba(X_test)
        all_results = st.session_state.get("all_model_results", {})
        best_res = all_results.get(best_model_name, {})
        y_test_roc = y_test
        if best_model_name == "XGBoost":
            le = best_res.get("label_encoder")
            if le is not None:
                known = set(le.classes_)
                y_test_roc = y_test.map(lambda v: le.transform([v])[0] if v in known else -1)

        n_classes = y_proba.shape[1]
        if n_classes == 2:
            from sklearn.metrics import roc_curve, auc
            fpr, tpr, _ = roc_curve(y_test_roc, y_proba[:, 1])
            auc_score = float(auc(fpr, tpr))
            fig_roc = plot_roc_curve(fpr, tpr, auc_score)
            st.plotly_chart(fig_roc, use_container_width=True)
        else:
            st.info("La curva ROC para clasificación multiclase se muestra como AUC-ROC en las métricas.")
    else:
        y_pred_res = best_model.predict(X_test)
        fig_res = plot_residuals(y_test, y_pred_res)
        st.plotly_chart(fig_res, use_container_width=True)
except Exception as exc:
    st.error(f"Error generando curva ROC/residuales: {exc}")

# ------------------------------------------------------------------
# 3. Elbow curve summary
# ------------------------------------------------------------------
st.subheader("3. Análisis de la Técnica del Codo")

if elbow_n and elbow_scores and elbow_point:
    try:
        metric_label = "Exactitud (CV)" if problem_type == "classification" else "R² (CV)"
        fig_elbow = plot_elbow_curve(elbow_n, elbow_scores, elbow_point, metric_label)
        st.plotly_chart(fig_elbow, use_container_width=True)
    except Exception as exc:
        st.error(f"Error graficando curva del codo: {exc}")

    best_score = max(elbow_scores) if elbow_scores else 0.0
    elbow_score_idx = elbow_n.index(elbow_point) if elbow_point in elbow_n else 0
    elbow_score_val = elbow_scores[elbow_score_idx] if elbow_score_idx < len(elbow_scores) else 0.0

    st.markdown(
        f"""
        <div class="recommendation-box">
            <strong>Interpretación del codo:</strong><br>
            El análisis identificó el punto de inflexión en <strong>n_estimators = {elbow_point}</strong>,
            donde el modelo alcanza un {metric_label} de <strong>{elbow_score_val:.4f}</strong>
            en validación cruzada. El rendimiento máximo observado fue <strong>{best_score:.4f}</strong>.
            Usar más árboles ({max(elbow_n)}) solo añadiría {(best_score - elbow_score_val)*100:.2f}
            puntos porcentuales adicionales con un costo computacional significativamente mayor.
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.info("Los datos de la técnica del codo no están disponibles. Regresa al Paso 3.")

# ------------------------------------------------------------------
# 4. SHAP Analysis — Improvement #8
# ------------------------------------------------------------------
st.subheader("4. Análisis SHAP")

n_rows = X.shape[0] if X is not None else 0
_shap_values_global = None

_is_tree_based = hasattr(best_model, "feature_importances_") or type(best_model).__name__ in (
    "DecisionTreeClassifier", "DecisionTreeRegressor",
    "RandomForestClassifier", "RandomForestRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "XGBClassifier", "XGBRegressor",
)

if len(df) <= 10000:
    if not _is_tree_based:
        st.info(
            "ℹ️ El análisis SHAP con TreeExplainer requiere un modelo basado en árboles "
            "(DecisionTree, RandomForest, GBM, XGBoost). El modelo actual no cumple este requisito."
        )
    else:
        try:
            import shap
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            with st.spinner("Calculando valores SHAP…"):
                explainer = shap.TreeExplainer(best_model)
                _X_sample = X_test[:200]
                shap_values_raw = explainer(_X_sample)
                _shap_values_global = shap_values_raw

            tab_bees, tab_wf, tab_bar = st.tabs(["🐝 Beeswarm", "💧 Waterfall", "📊 Importancia SHAP"])

            with tab_bees:
                try:
                    shap.plots.beeswarm(shap_values_raw, show=False)
                    fig_bees = plt.gcf()
                    fig_bees.patch.set_facecolor("#0a0e1a")
                    buf_bees = io.BytesIO()
                    fig_bees.savefig(buf_bees, format="png", bbox_inches="tight",
                                     facecolor="#0a0e1a", dpi=120)
                    buf_bees.seek(0)
                    plt.close(fig_bees)
                    st.image(buf_bees)
                except Exception as exc_bees:
                    try:
                        shap_arr = shap_values_raw.values
                        if shap_arr.ndim == 3:
                            shap_arr = np.mean(np.abs(shap_arr), axis=0)
                        fig_sum, _ax_sum = plt.subplots(figsize=(10, 6))
                        fig_sum.patch.set_facecolor("#0a0e1a")
                        shap.summary_plot(
                            shap_arr, _X_sample,
                            feature_names=feature_names_out,
                            show=False, max_display=15,
                        )
                        buf_sum = io.BytesIO()
                        fig_sum.savefig(buf_sum, format="png", bbox_inches="tight",
                                        facecolor="#0a0e1a", dpi=120)
                        buf_sum.seek(0)
                        plt.close(fig_sum)
                        st.image(buf_sum)
                    except Exception:
                        st.warning(f"No se pudo generar beeswarm: {exc_bees}")

            with tab_wf:
                try:
                    shap.plots.waterfall(shap_values_raw[0], show=False)
                    fig_wf = plt.gcf()
                    fig_wf.patch.set_facecolor("#0a0e1a")
                    buf_wf = io.BytesIO()
                    fig_wf.savefig(buf_wf, format="png", bbox_inches="tight",
                                   facecolor="#0a0e1a", dpi=120)
                    buf_wf.seek(0)
                    plt.close(fig_wf)
                    st.image(buf_wf)
                except Exception as exc_wf:
                    st.info(f"Waterfall no disponible: {exc_wf}")

            with tab_bar:
                try:
                    if hasattr(shap_values_raw, "values"):
                        shap_vals_arr = shap_values_raw.values
                    else:
                        shap_vals_arr = np.array(shap_values_raw)
                    if shap_vals_arr.ndim == 3:
                        shap_vals_arr = np.mean(np.abs(shap_vals_arr), axis=0)
                    mean_abs_shap = np.abs(shap_vals_arr).mean(axis=0)
                    n_align = min(len(mean_abs_shap), len(feature_names_out))
                    mean_abs_shap = mean_abs_shap[:n_align]
                    feat_labels = list(feature_names_out)[:n_align]
                    sort_order = np.argsort(mean_abs_shap)[::-1]
                    fig_shap_bar_plotly = go.Figure(go.Bar(
                        x=mean_abs_shap[sort_order],
                        y=[feat_labels[i] for i in sort_order],
                        orientation="h",
                        marker_color="#00d4ff",
                    ))
                    fig_shap_bar_plotly.update_layout(
                        title="Importancia SHAP — Media |SHAP|",
                        xaxis_title="Mean |SHAP value|",
                        template="plotly_dark",
                        margin=dict(t=50, b=40, l=10, r=20),
                        yaxis=dict(autorange="reversed"),
                    )
                    st.plotly_chart(fig_shap_bar_plotly, use_container_width=True)
                except Exception as exc_sbar:
                    st.warning(f"Bar SHAP no disponible: {exc_sbar}")

        except ImportError:
            st.info("ℹ️ El paquete `shap` no está instalado. Instálalo con `pip install shap`.")
        except Exception as exc:
            st.warning(
                f"⚠️ No se pudieron calcular los valores SHAP: {exc}\n\n"
                "Se mostrará la importancia de características estándar como alternativa."
            )
            try:
                imp_df = get_feature_importances(best_model, feature_names_out)
                fig_imp = plot_feature_importance(imp_df, title="Importancia de Características (alternativa a SHAP)")
                st.plotly_chart(fig_imp, use_container_width=True)
            except Exception:
                pass
else:
    st.info(
        f"ℹ️ El dataset tiene {n_rows:,} filas. El cálculo SHAP se omite para datasets "
        "mayores a 10,000 filas por rendimiento. Se muestra la importancia estándar:"
    )
    try:
        imp_df = get_feature_importances(best_model, feature_names_out)
        fig_imp = plot_feature_importance(imp_df, title="Importancia de Características")
        st.plotly_chart(fig_imp, use_container_width=True)
    except Exception as exc:
        st.error(f"Error: {exc}")

# SHAP explainer box — #8 Spanish explanation
with st.expander("¿Qué significa esto? 🧠"):
    st.markdown(
        """
        SHAP mide cuánto contribuye cada variable a la predicción. Valores positivos empujan hacia la clase positiva (ej. enfermedad presente), valores negativos hacia la negativa. En el beeswarm cada punto es un paciente: color rojo = valor alto de la variable, azul = valor bajo.
        """
    )

# ------------------------------------------------------------------
# 5. 🩺 Predicción Individual — Improvement #9
# ------------------------------------------------------------------
st.subheader("🩺 Predicción Individual")

_has_model = st.session_state.get("best_model") is not None
_has_feature_columns = bool(st.session_state.get("feature_columns") or st.session_state.get("feature_names_out"))

if _has_model and _has_feature_columns:
    try:
        st.markdown(
            """
            <div class="recommendation-box">
                Ajusta los valores de cada variable clínica para obtener una predicción personalizada.
            </div>
            """,
            unsafe_allow_html=True,
        )

        df_orig = st.session_state.get("uploaded_df")
        # Prefer feature_columns (session state key used in spec), fall back to feature_names_out
        _feature_names = (
            st.session_state.get("feature_columns")
            or st.session_state.get("feature_names_out", [])
        )

        # Collect input values
        input_values = {}
        n_features = len(_feature_names)
        n_cols_per_row = 3
        feature_chunks = [_feature_names[i:i+n_cols_per_row] for i in range(0, n_features, n_cols_per_row)]

        for chunk in feature_chunks:
            cols_inp = st.columns(len(chunk))
            for col_inp, col in zip(cols_inp, chunk):
                with col_inp:
                    if df_orig is not None and col in df_orig.columns:
                        series = df_orig[col].dropna()
                        if pd.api.types.is_numeric_dtype(series):
                            min_v = float(series.min())
                            max_v = float(series.max())
                            med_v = float(series.median())
                            if min_v == max_v:
                                max_v = min_v + 1.0
                            input_values[col] = st.slider(
                                label=col, min_value=min_v, max_value=max_v, value=med_v,
                            )
                        else:
                            opts = series.unique().tolist()
                            input_values[col] = st.selectbox(label=col, options=opts)
                    else:
                        input_values[col] = st.number_input(col, value=0.0)

        if st.button("🔬 Predecir", type="primary"):
            try:
                input_df = pd.DataFrame([input_values])
                for col in _feature_names:
                    if col not in input_df.columns:
                        input_df[col] = 0

                pred = best_model.predict(input_df[_feature_names])
                has_proba = hasattr(best_model, "predict_proba")

                if has_proba and problem_type == "classification":
                    proba_arr = best_model.predict_proba(input_df[_feature_names])[0]
                    if len(proba_arr) >= 2:
                        risk_proba = float(proba_arr[1])
                    else:
                        risk_proba = float(proba_arr[0])
                else:
                    risk_proba = None

                # Save result
                _pred_data = {
                    "inputs": input_values,
                    "result": pred[0],
                    "proba": risk_proba,
                    # backward-compat keys
                    "input": input_values,
                    "prediction": pred[0],
                }
                st.session_state.last_individual_prediction = _pred_data
                st.session_state["last_prediction"] = _pred_data

                if problem_type == "classification":
                    pred_class = int(pred[0]) if str(pred[0]).isdigit() else pred[0]
                    if risk_proba is not None:
                        if risk_proba < 0.4:
                            badge_html = (
                                '<div style="background:#00aa44;padding:0.6rem 1.5rem;border-radius:24px;'
                                'font-weight:700;font-family:Orbitron,sans-serif;color:#fff;'
                                'display:inline-block;margin:0.5rem 0;font-size:1rem;letter-spacing:1px;">'
                                '🟢 Bajo Riesgo</div>'
                            )
                        else:
                            badge_html = (
                                '<div style="background:#ff4444;padding:0.6rem 1.5rem;border-radius:24px;'
                                'font-weight:700;font-family:Orbitron,sans-serif;color:#fff;'
                                'display:inline-block;margin:0.5rem 0;font-size:1rem;letter-spacing:1px;">'
                                '🔴 Alto Riesgo</div>'
                            )
                        st.markdown(badge_html, unsafe_allow_html=True)

                        # Gauge with mode="gauge+number+delta"
                        mean_proba = 50.0  # neutral reference
                        fig_gauge = go.Figure(go.Indicator(
                            mode="gauge+number+delta",
                            value=risk_proba * 100,
                            delta={"reference": mean_proba, "valueformat": ".1f"},
                            domain={"x": [0, 1], "y": [0, 1]},
                            title={"text": "Probabilidad de Riesgo %"},
                            gauge={
                                "axis": {"range": [0, 100]},
                                "bar": {"color": "#00d4ff"},
                                "steps": [
                                    {"range": [0, 40], "color": "#00ff88"},
                                    {"range": [40, 70], "color": "#ffaa00"},
                                    {"range": [70, 100], "color": "#ff4444"},
                                ],
                            },
                        ))
                        fig_gauge.update_layout(template="plotly_dark", height=350)
                        st.plotly_chart(fig_gauge, use_container_width=True)
                    else:
                        st.metric("Predicción", str(pred[0]))
                else:
                    # Regression
                    pred_val = float(pred[0])
                    target_mean = float(df[target_col].mean()) if df is not None and target_col in df.columns else 0.0
                    st.metric(
                        "Valor Predicho",
                        f"{pred_val:.2f}",
                        delta=f"{pred_val - target_mean:.2f} vs media",
                    )

                # Individual SHAP contributions (top 3)
                if _shap_values_global is not None:
                    try:
                        import shap
                        if hasattr(best_model, "feature_importances_"):
                            explainer_ind = shap.TreeExplainer(best_model)
                        else:
                            explainer_ind = shap.LinearExplainer(best_model, X_train)
                        shap_ind = explainer_ind(input_df[_feature_names])
                        ind_vals = shap_ind.values
                        if ind_vals.ndim > 1:
                            ind_vals = ind_vals[0]
                        top3_idx = np.argsort(np.abs(ind_vals))[-3:][::-1]
                        st.markdown("**Top 3 factores contribuyentes (SHAP individual):**")
                        for idx in top3_idx:
                            feat_n = _feature_names[idx] if idx < len(_feature_names) else f"F{idx}"
                            contrib = ind_vals[idx]
                            direction = "↑ positivo" if contrib > 0 else "↓ negativo"
                            st.markdown(f"- **{feat_n}**: {contrib:.4f} ({direction})")
                    except Exception as exc_ind:
                        st.info(f"SHAP individual no disponible: {exc_ind}")

            except Exception as exc_pred:
                st.error(f"Error en predicción: {exc_pred}")

            st.toast("🔬 Predicción completada", icon="✅")

    except Exception as exc_panel:
        st.error(f"Error en panel de predicción individual: {exc_panel}")
else:
    st.info("Entrena primero los modelos en el Paso 3 para activar la predicción individual.")

# ------------------------------------------------------------------
# 6. Clinical interpretation
# ------------------------------------------------------------------
st.subheader("6. Interpretación Clínica")

try:
    imp_df_clin = get_feature_importances(best_model, feature_names_out)
    top5 = imp_df_clin.head(5)

    _context_interpretations = {
        "glucos": "La glucosa es un marcador central del metabolismo. Niveles >126 mg/dL en ayunas sugieren diabetes.",
        "hemoglob": "La hemoglobina indica la capacidad de transporte de oxígeno. Valores bajos pueden señalar anemia.",
        "creatinin": "La creatinina refleja la función renal. Niveles elevados pueden indicar daño renal.",
        "presion": "La presión arterial es un factor de riesgo cardiovascular independiente.",
        "tension": "La presión arterial es un factor de riesgo cardiovascular independiente.",
        "edad": "La edad es un predictor robusto en la mayoría de los modelos clínicos.",
        "age": "La edad es un predictor robusto en la mayoría de los modelos clínicos.",
        "imc": "El IMC correlaciona con riesgo metabólico, cardiovascular y oncológico.",
        "bmi": "El IMC correlaciona con riesgo metabólico, cardiovascular y oncológico.",
        "colesterol": "El colesterol LDL elevado es factor de riesgo cardiovascular mayor.",
        "cholesterol": "El colesterol LDL elevado es factor de riesgo cardiovascular mayor.",
        "insulina": "La insulina refleja la sensibilidad/resistencia metabólica.",
        "hba1c": "La HbA1c mide el control glucémico de los últimos 2-3 meses.",
    }

    for _, row in top5.iterrows():
        feat = str(row["feature"]).lower()
        imp = row["importance"]
        interpretation = None
        for key, msg in _context_interpretations.items():
            if key in feat:
                interpretation = msg
                break

        if interpretation is None:
            interpretation = (
                f"Esta variable aporta **{imp:.4f}** de importancia al modelo. "
                f"Consultar con el equipo clínico su relevancia en el contexto de {clinical_context}."
            )

        st.markdown(
            f"""
            <div class="recommendation-box">
                <strong>🔬 {row['feature']}</strong> (importancia: {imp:.4f})<br>
                {interpretation}
            </div>
            """,
            unsafe_allow_html=True,
        )
except Exception as exc:
    st.error(f"Error en interpretación clínica: {exc}")

# ------------------------------------------------------------------
# 7. Next steps
# ------------------------------------------------------------------
st.subheader("7. Próximos Pasos Recomendados")

context_steps = {
    "Oncología": [
        "Validar el modelo con datos de un segundo centro hospitalario antes de uso clínico.",
        "Revisar los biomarcadores más importantes con el equipo de oncología.",
        "Considerar variables de estadificación (TNM) si no están incluidas.",
        "Evaluar el modelo en subgrupos (por edad, estadio, tratamiento previo).",
        "Documentar el protocolo de recolección de datos para reproducibilidad.",
    ],
    "Cardiología": [
        "Validar con la escala de Framingham o SCORE como referencia externa.",
        "Incluir variables de estilo de vida (tabaquismo, actividad física) si están disponibles.",
        "Verificar que los valores de presión arterial y colesterol estén en las unidades correctas.",
        "Evaluar el modelo prospectivamente en la consulta cardíaca.",
        "Comparar con guías clínicas ACC/AHA para consistencia.",
    ],
    "Diabetes": [
        "Comparar las predicciones con el criterio ADA para diagnóstico de diabetes.",
        "Incluir HbA1c y glucosa en ayunas si no están presentes.",
        "Revisar la importancia del IMC y la edad, predictores clave en diabetes tipo 2.",
        "Evaluar el modelo en pacientes con y sin tratamiento antidiabético.",
        "Considerar la variabilidad glucémica como variable adicional si hay datos longitudinales.",
    ],
}

default_steps = [
    "Validar el modelo con datos externos (otro hospital o periodo de tiempo diferente).",
    "Revisar con el equipo clínico las variables de mayor importancia identificadas.",
    "Documentar las limitaciones del modelo (sesgo de selección, variables faltantes).",
    "Establecer un umbral de clasificación apropiado según el costo clínico de los errores.",
    "Planificar una revisión periódica del rendimiento del modelo con datos nuevos.",
]

steps = context_steps.get(clinical_context, default_steps)
for step in steps:
    st.info(f"➡️ {step}")

# ------------------------------------------------------------------
# 8. Downloads — Improvement #10
# ------------------------------------------------------------------
st.subheader("8. Descargas")


def generate_rich_report(session_state) -> str:
    """Generate a rich HTML report from session_state data."""
    import plotly.graph_objects as go  # local import to avoid circular issues

    _best_model_name = session_state.get("best_model_name", "N/A")
    _clinical_context = session_state.get("clinical_context", "General")
    _target_col = session_state.get("target_col", "N/A")
    _problem_type_raw = session_state.get("problem_type", "classification")
    _problem_type = "Clasificación" if _problem_type_raw == "classification" else "Regresión"
    _eval_res = session_state.get("evaluation_results") or {}
    _all_results = session_state.get("all_model_results") or {}
    _feature_names = session_state.get("feature_names_out", [])
    _best_model_obj = session_state.get("best_model")
    _last_pred = session_state.get("last_prediction") or session_state.get("last_individual_prediction")
    _elbow_pt = session_state.get("elbow_point")
    _df = session_state.get("uploaded_df")

    # Dataset shape
    _shape_str = f"{_df.shape[0]:,} filas × {_df.shape[1]} columnas" if _df is not None else "N/A"

    # Best model top metric score
    _best_score_val = session_state.get("best_score")
    _best_score_str = f"{_best_score_val:.4f}" if isinstance(_best_score_val, float) else "N/A"

    # Metric names map
    metric_names_map = {
        "accuracy": "Exactitud", "precision": "Precisión", "recall": "Recall",
        "f1": "F1-Score", "roc_auc": "AUC-ROC",
        "mae": "MAE", "rmse": "RMSE", "r2": "R²", "adj_r2": "R² Ajustado",
    }

    # Metrics table rows (Mejor Modelo section)
    metrics_rows = "".join(
        f"<tr><td>{metric_names_map.get(k, k)}</td><td><strong>{v:.4f}</strong></td></tr>"
        for k, v in _eval_res.items()
        if isinstance(v, float)
    )

    # Best model params (trimmed to 5 key params)
    _best_params_html = ""
    if _best_model_obj is not None:
        try:
            _all_params = _best_model_obj.get_params()
            _top5_params = dict(list(_all_params.items())[:5])
            _best_params_html = "".join(
                f"<tr><td>{k}</td><td>{v}</td></tr>"
                for k, v in _top5_params.items()
            )
        except Exception:
            _best_params_html = ""

    # Feature importances
    imp_rows = ""
    if _best_model_obj is not None and _feature_names:
        try:
            from utils.models import get_feature_importances as _get_fi
            imp_df_r = _get_fi(_best_model_obj, _feature_names)
            imp_rows = "".join(
                f"<tr><td>{r['feature']}</td><td>{r['importance']:.6f}</td></tr>"
                for _, r in imp_df_r.head(15).iterrows()
            )
        except Exception:
            pass

    # Models comparison table (all metrics)
    models_rows = ""
    for name, res in _all_results.items():
        tm = res.get("test_metrics", {})
        cv = res.get("cv_score", float("nan"))
        metric_key = "accuracy" if _problem_type_raw == "classification" else "r2"
        primary_score = tm.get(metric_key, float("nan"))
        f1_val = tm.get("f1", "")
        auc_val = tm.get("roc_auc", "")
        rmse_val = tm.get("rmse", "")
        r2_val = tm.get("r2", "")
        primary_score_str = f"{primary_score:.4f}" if isinstance(primary_score, float) else "N/A"
        f1_str = f"{f1_val:.4f}" if isinstance(f1_val, float) else "N/A"
        auc_str = f"{auc_val:.4f}" if isinstance(auc_val, float) else "N/A"
        rmse_str = f"{rmse_val:.4f}" if isinstance(rmse_val, float) else "N/A"
        r2_str = f"{r2_val:.4f}" if isinstance(r2_val, float) else "N/A"
        extra = ""
        if _problem_type_raw == "classification":
            extra = (
                f"<td>{f1_str}</td>"
                f"<td>{auc_str}</td>"
            )
        else:
            extra = (
                f"<td>{rmse_str}</td>"
                f"<td>{r2_str}</td>"
            )
        models_rows += (
            f"<tr><td>{name}</td><td>{cv:.4f}</td>"
            f"<td>{primary_score_str}</td>"
            f"{extra}</tr>"
        )

    models_header_extra = (
        "<th>F1</th><th>AUC-ROC</th>"
        if _problem_type_raw == "classification"
        else "<th>RMSE</th><th>R²</th>"
    )

    # Plotly chart embed (model comparison bar chart)
    _chart_html = ""
    if _all_results:
        try:
            metric_key_chart = "accuracy" if _problem_type_raw == "classification" else "r2"
            names_chart = []
            scores_chart = []
            for name, res in _all_results.items():
                tm = res.get("test_metrics", {})
                score = tm.get(metric_key_chart, float("nan"))
                if not (isinstance(score, float) and score != score):  # skip NaN
                    names_chart.append(name)
                    scores_chart.append(float(score) if isinstance(score, float) else 0.0)
            if names_chart:
                fig_bar = go.Figure(go.Bar(
                    x=names_chart,
                    y=scores_chart,
                    marker_color=["#00d4ff" if n == _best_model_name else "#7c3aed" for n in names_chart],
                ))
                fig_bar.update_layout(
                    title="Comparación de Modelos",
                    template="plotly_dark",
                    margin=dict(t=50, b=40, l=40, r=20),
                    yaxis_title="Score",
                )
                _chart_html = fig_bar.to_html(full_html=False, include_plotlyjs="cdn")
        except Exception:
            _chart_html = ""

    # Individual prediction section
    ind_pred_html = ""
    if _last_pred:
        p_val = _last_pred.get("prediction", _last_pred.get("result", "N/A"))
        p_proba = _last_pred.get("proba")
        proba_str = f"{p_proba*100:.1f}%" if p_proba is not None else "N/A"
        ind_pred_html = f"""
        <h2>Predicción Individual</h2>
        <p>Resultado: <strong>{p_val}</strong> | Probabilidad de riesgo: <strong>{proba_str}</strong></p>
        """
    else:
        ind_pred_html = """
        <h2>Predicción Individual</h2>
        <p>No se realizó predicción individual</p>
        """

    # Recomendaciones: top 5 feature names with mean value
    recom_html = ""
    if _best_model_obj is not None and _feature_names and _df is not None:
        try:
            from utils.models import get_feature_importances as _get_fi
            imp_df_r2 = _get_fi(_best_model_obj, _feature_names)
            top5_feats = imp_df_r2.head(5)
            recom_items = []
            for _, row in top5_feats.iterrows():
                feat = row["feature"]
                mean_val = ""
                if feat in _df.columns and pd.api.types.is_numeric_dtype(_df[feat]):
                    mean_val = f" (media: {_df[feat].mean():.4f})"
                recom_items.append(f"<li><strong>{feat}</strong>{mean_val}</li>")
            recom_html = "<ul>" + "".join(recom_items) + "</ul>"
        except Exception:
            recom_html = "<p>No disponible</p>"
    else:
        recom_html = "<p>No disponible</p>"

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PACE Clinical Analysis — Reporte Clínico</title>
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;400;600&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg: #0a0e1a; --bg2: #0d1224; --accent: #00d4ff; --green: #00ff88;
            --text: #ffffff; --muted: #8892a4;
        }}
        body {{ font-family: 'Inter', sans-serif; background: var(--bg); color: var(--text);
                max-width: 960px; margin: 40px auto; padding: 0 24px; }}
        h1 {{ font-family: 'Orbitron', sans-serif; color: var(--accent);
              border-bottom: 2px solid var(--accent); padding-bottom: 10px; font-size: 1.6rem; }}
        h2 {{ color: var(--accent); font-family: 'Orbitron', sans-serif;
              font-size: 1rem; margin-top: 2rem; letter-spacing: 1px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 1rem 0;
                 border: 1px solid rgba(0,212,255,0.3); }}
        th {{ background: rgba(0,212,255,0.15); color: var(--accent); padding: 10px;
              text-align: left; border-bottom: 2px solid var(--accent);
              border: 1px solid rgba(0,212,255,0.3); }}
        td {{ padding: 8px 10px; border: 1px solid rgba(0,212,255,0.15); color: var(--text); }}
        tr:hover td {{ background: rgba(0,212,255,0.05); }}
        .disclaimer {{ background: rgba(255,213,0,0.08); border: 1px solid rgba(255,213,0,0.35);
                       border-radius: 8px; padding: 12px 16px; color: #ffd700; margin: 1.5rem 0; }}
        .badge {{ background: linear-gradient(90deg, var(--accent), var(--green));
                  color: #0a0e1a; padding: 3px 10px; border-radius: 20px;
                  font-size: 0.85rem; font-weight: 700; display: inline-block; }}
        footer {{ margin-top: 3rem; color: var(--muted); font-size: 0.8rem; text-align: center;
                  border-top: 1px solid rgba(0,212,255,0.1); padding-top: 1rem; }}
        ul li, ol li {{ margin: 0.4rem 0; color: var(--text); }}
    </style>
</head>
<body>
    <h1>🏥 PACE Clinical Analysis</h1>
    <p style="color:var(--muted); font-size:0.85rem;">Generado: {generated_at}</p>

    <div class="disclaimer">
        ⚠️ <strong>Aviso Legal (Disclaimer Clínico):</strong> Este análisis es solo para fines
        educativos e investigación. No reemplaza el criterio médico profesional ni constituye
        consejo clínico. Los resultados deben ser validados por profesionales de la salud antes
        de cualquier uso en entornos clínicos.
    </div>

    <h2>Resumen Ejecutivo</h2>
    <p>Dataset: <strong>{_shape_str}</strong> &nbsp;|&nbsp;
       Tipo de problema: <strong>{_problem_type}</strong><br>
       Mejor modelo: <span class="badge">⭐ {_best_model_name}</span> &nbsp;|&nbsp;
       Score CV: <strong>{_best_score_str}</strong> &nbsp;|&nbsp;
       Contexto clínico: <strong>{_clinical_context}</strong><br>
       Variable objetivo: <strong>{_target_col}</strong></p>

    <h2>Modelos Evaluados</h2>
    <table>
        <tr><th>Modelo</th><th>Score CV</th><th>Score Test</th>{models_header_extra}</tr>
        {models_rows if models_rows else "<tr><td colspan='5'>No disponible</td></tr>"}
    </table>

    {_chart_html}

    <h2>Mejor Modelo: {_best_model_name}</h2>
    <h2 style="font-size:0.85rem;">Hiperparámetros</h2>
    <table>
        <tr><th>Parámetro</th><th>Valor</th></tr>
        {_best_params_html if _best_params_html else "<tr><td colspan='2'>No disponible</td></tr>"}
    </table>
    <h2 style="font-size:0.85rem;">Métricas de Rendimiento</h2>
    <table>
        <tr><th>Métrica</th><th>Valor</th></tr>
        {metrics_rows if metrics_rows else "<tr><td colspan='2'>No disponible</td></tr>"}
    </table>

    {ind_pred_html}

    <h2>Recomendaciones — Top 5 Variables</h2>
    {recom_html}

    <footer>
        Generado por PACE Clinical Analysis App &nbsp;|&nbsp; {generated_at}
    </footer>
</body>
</html>"""


col_dl1, col_dl2, col_dl3 = st.columns(3)

with col_dl1:
    st.markdown("**📦 Descargar modelo entrenado (.pkl)**")
    try:
        import joblib
        model_buffer = io.BytesIO()
        joblib.dump(best_model, model_buffer)
        model_buffer.seek(0)
        st.download_button(
            label="⬇️ Descargar modelo (.pkl)",
            data=model_buffer,
            file_name=f"modelo_pace_{best_model_name.replace(' ', '_').lower()}.pkl",
            mime="application/octet-stream",
        )
        st.caption("El modelo puede cargarse con `joblib.load('archivo.pkl')` en Python.")
    except Exception as exc:
        st.error(f"Error preparando descarga del modelo: {exc}")

with col_dl2:
    st.markdown("**📄 Descargar reporte clínico (.html)**")
    try:
        rich_report = generate_rich_report(st.session_state)
        st.download_button(
            label="📄 Descargar Reporte HTML",
            data=rich_report.encode("utf-8"),
            file_name="reporte_clinico.html",
            mime="text/html",
        )
        st.caption("Abre el archivo .html en cualquier navegador para ver el reporte completo.")
    except Exception as exc:
        st.error(f"Error generando reporte HTML: {exc}")

with col_dl3:
    st.markdown("**📊 Descargar métricas (.csv)**")
    try:
        all_results = st.session_state.get("all_model_results") or {}
        metrics_rows_list = []
        for name, res in all_results.items():
            tm = res.get("test_metrics", {})
            row_m = {"Modelo": name, "Score_CV": res.get("cv_score", float("nan"))}
            row_m.update({k: v for k, v in tm.items() if isinstance(v, (int, float))})
            metrics_rows_list.append(row_m)

        if metrics_rows_list:
            metrics_csv_df = pd.DataFrame(metrics_rows_list)
            st.download_button(
                label="📊 Descargar Métricas CSV",
                data=metrics_csv_df.to_csv(index=False).encode("utf-8"),
                file_name="metricas_modelos.csv",
                mime="text/csv",
            )
        else:
            st.info("Métricas no disponibles todavía.")
    except Exception as exc:
        st.error(f"Error preparando CSV de métricas: {exc}")

# ------------------------------------------------------------------
# 9. Reset
# ------------------------------------------------------------------
st.markdown("---")
if st.button("🔄 Reiniciar análisis", type="secondary"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()
