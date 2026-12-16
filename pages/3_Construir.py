"""
pages/3_Construir.py
PACE Step 3 — Construcción de Modelos
"""

import os
import time
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Construir — PACE Clínico",
    layout="wide",
    page_icon="🔧",
)

_css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
if os.path.exists(_css_path):
    with open(_css_path, "r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Guards
# ------------------------------------------------------------------
if st.session_state.get("uploaded_df") is None:
    st.warning("⚠️ Primero carga datos en la página **1 · Plan**.")
    st.stop()

if not st.session_state.get("feature_cols"):
    st.warning("⚠️ Selecciona las características en la página **1 · Plan** antes de construir modelos.")
    st.stop()

# ------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------
from utils.preprocessing import preprocess_for_modeling
from utils.models import (
    get_elbow_data,
    find_elbow_point,
    train_all_models,
    evaluate_model,
    get_feature_importances,
)
from utils.visualizations import (
    plot_elbow_curve,
    plot_confusion_matrix,
    plot_residuals,
    plot_feature_importance,
    plot_decision_tree,
    plot_interactive_tree,
    plot_model_radar,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ------------------------------------------------------------------
# Local variables
# ------------------------------------------------------------------
df: pd.DataFrame = st.session_state.uploaded_df
target_col: str = st.session_state.get("target_col", "")
feature_cols: list = st.session_state.get("feature_cols", [])
problem_type: str = st.session_state.get("problem_type", "classification")

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="pace-header">
        <h1>🔧 Paso 3: CONSTRUCCIÓN DE MODELOS</h1>
        <p>Entrena y compara Árboles de Decisión, Bosque Aleatorio, GBM y XGBoost con ajuste automático.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Improvement #1 — PACE step indicator (step 3 active)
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
            <div style="width:48px;height:48px;border-radius:50%;background:#00d4ff;color:#0a0e1a;
                        display:flex;align-items:center;justify-content:center;
                        font-family:'Orbitron',sans-serif;font-weight:700;font-size:1rem;
                        box-shadow:0 0 16px #00d4ff;">3</div>
            <div style="font-size:0.75rem;color:#00d4ff;margin-top:0.4rem;font-family:'Inter',sans-serif;">Construir</div>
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
# Config info box
# ------------------------------------------------------------------
st.info(
    f"⚙️ **Configuración detectada:** Variable objetivo: **{target_col}** | "
    f"Características: **{len(feature_cols)}** | "
    f"Tipo: **{'Clasificación' if problem_type == 'classification' else 'Regresión'}**\n\n"
    "Se usará validación cruzada de 5 pliegues (5-fold CV) con RandomizedSearchCV. "
    "El conjunto de prueba se reserva como el 20% de los datos (test_size=0.2, random_state=42)."
)

# ------------------------------------------------------------------
# Preprocess
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_preprocessing(df_hash, target, features, ptype):
    df_local = st.session_state.uploaded_df
    return preprocess_for_modeling(df_local, target, features)


with st.spinner("Preprocesando datos…"):
    try:
        X, y, preprocessor = preprocess_for_modeling(df, target_col, feature_cols)
        st.session_state.preprocessor = preprocessor
        st.session_state.X_transformed = X
        st.session_state.y = y
    except Exception as exc:
        st.error(f"❌ Error en preprocesamiento: {exc}")
        st.stop()

# Feature names after transformation
numeric_feats = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_feats = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()
feature_names_out = numeric_feats + categorical_feats
st.session_state.feature_names_out = feature_names_out

# ------------------------------------------------------------------
# Elbow curve section
# ------------------------------------------------------------------
st.subheader("📐 Método del Codo")

st.markdown(
    """
    <div class="recommendation-box">
        <strong>¿Qué es la técnica del codo?</strong> Entrena el Bosque Aleatorio con distintos números
        de árboles y detecta el punto donde el rendimiento deja de mejorar significativamente.
        Usar más árboles del necesario aumenta el tiempo de cómputo sin mejorar el modelo.
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("elbow_n") is None:
    with st.spinner("Calculando curva del codo… (puede tomar un momento)"):
        try:
            elbow_n, elbow_scores = get_elbow_data(X, y, problem_type)
            elbow_point = find_elbow_point(elbow_n, elbow_scores)
            st.session_state.elbow_n = elbow_n
            st.session_state.elbow_scores = elbow_scores
            st.session_state.elbow_point = elbow_point
        except Exception as exc:
            st.error(f"Error calculando curva del codo: {exc}")
            elbow_n, elbow_scores, elbow_point = [10, 50, 100], [0.6, 0.75, 0.78], 50
            st.session_state.elbow_n = elbow_n
            st.session_state.elbow_scores = elbow_scores
            st.session_state.elbow_point = elbow_point

elbow_n = st.session_state.elbow_n
elbow_scores = st.session_state.elbow_scores
elbow_point = st.session_state.elbow_point

metric_label = "Exactitud (CV)" if problem_type == "classification" else "R² (CV)"

try:
    fig_elbow = plot_elbow_curve(elbow_n, elbow_scores, elbow_point, metric_label)
    st.plotly_chart(fig_elbow, use_container_width=True)
except Exception as exc:
    st.error(f"Error graficando curva del codo: {exc}")

st.success(
    f"📌 **El codo se detectó en n_estimators = {elbow_point}**. "
    f"Se recomienda usar **{elbow_point} árboles** para equilibrar precisión y velocidad de entrenamiento."
)

# ------------------------------------------------------------------
# Model training section
# ------------------------------------------------------------------
st.subheader("🏋️ Entrenamiento de Modelos")

train_button = st.button("🚀 Entrenar todos los modelos", type="primary",
                         disabled=st.session_state.get("models_trained", False))

if train_button or st.session_state.get("models_trained", False):

    if not st.session_state.get("models_trained", False):
        progress_bar = st.progress(0, text="Iniciando entrenamiento…")

        # Improvement #12 — custom HTML spinner
        spinner_html = """<div style="display:flex;align-items:center;gap:12px;padding:16px;background:rgba(0,212,255,0.1);border-radius:12px;border:1px solid #00d4ff;margin:8px 0;">
<div style="width:36px;height:36px;border:3px solid #0a0e1a;border-top:3px solid #00d4ff;border-radius:50%;animation:spin 1s linear infinite;"></div>
<span style="color:#00d4ff;font-family:'Orbitron',sans-serif;font-size:14px;">Entrenando modelos clínicos...</span>
</div><style>@keyframes spin{0%{transform:rotate(0deg)}100%{transform:rotate(360deg)}}</style>"""
        spinner_placeholder = st.empty()
        spinner_placeholder.markdown(spinner_html, unsafe_allow_html=True)

        try:
            if problem_type == "classification":
                y_strat = y
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y_strat
                    )
                except Exception:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42
                    )
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )

            progress_bar.progress(20, text="Dividiendo datos…")

            results = train_all_models(X_train, y_train, problem_type)
            progress_bar.progress(80, text="Evaluando modelos…")

            for name, res in results.items():
                if res.get("model") is None:
                    res["test_metrics"] = {}
                    continue
                try:
                    y_test_eval = y_test
                    if name == "XGBoost" and problem_type == "classification" and res.get("label_encoder"):
                        le = res["label_encoder"]
                        known = set(le.classes_)
                        y_test_eval = y_test.map(lambda v: le.transform([v])[0] if v in known else -1)
                    metrics = evaluate_model(res["model"], X_test, y_test_eval, problem_type)
                    res["test_metrics"] = metrics
                except Exception as exc:
                    res["test_metrics"] = {"error": str(exc)}

            progress_bar.progress(100, text="¡Listo!")
            time.sleep(0.3)
            progress_bar.empty()
            spinner_placeholder.empty()

            st.session_state.all_model_results = results
            st.session_state.models_trained = True

            valid = {n: r for n, r in results.items() if r.get("model") is not None and not np.isnan(r.get("cv_score", float("nan")))}
            if valid:
                best_name = max(valid, key=lambda n: valid[n]["cv_score"])
                st.session_state.best_model = valid[best_name]["model"]
                st.session_state.best_model_name = best_name
                st.session_state.evaluation_results = valid[best_name].get("test_metrics", {})
                # Store best score for dashboard
                st.session_state.best_score = valid[best_name].get("cv_score")

            # Improvement #12 — balloons after best model identified
            st.balloons()
            st.rerun()

        except Exception as exc:
            spinner_placeholder.empty()
            st.error(f"❌ Error durante el entrenamiento: {exc}")

    # --- Results are available ---
    results = st.session_state.all_model_results
    if results:
        # --- Model comparison table ---
        st.subheader("📊 Comparación de Modelos")

        metric_key = "accuracy" if problem_type == "classification" else "r2"
        metric_label_display = "Exactitud (Test)" if problem_type == "classification" else "R² (Test)"

        rows = []
        for name, res in results.items():
            test_m = res.get("test_metrics", {})
            row = {
                "Modelo": name,
                "Score CV (5-fold)": round(res.get("cv_score", float("nan")), 4),
                metric_label_display: round(test_m.get(metric_key, float("nan")), 4),
            }
            if problem_type == "classification":
                row["F1 (Test)"] = round(test_m.get("f1", float("nan")), 4)
                row["AUC-ROC"] = round(test_m.get("roc_auc", float("nan")), 4)
            else:
                row["RMSE (Test)"] = round(test_m.get("rmse", float("nan")), 4)
                row["MAE (Test)"] = round(test_m.get("mae", float("nan")), 4)
            rows.append(row)

        compare_df = pd.DataFrame(rows).sort_values("Score CV (5-fold)", ascending=False).reset_index(drop=True)
        st.dataframe(compare_df, use_container_width=True)

        best_name = st.session_state.get("best_model_name", "")
        st.success(
            f"⭐ **Modelo Recomendado:** {best_name} — "
            f"Score CV = {results[best_name]['cv_score']:.4f}"
        )

        # ------------------------------------------------------------------
        # Improvement #6 — Model Radar Chart
        # ------------------------------------------------------------------
        st.subheader("📡 Radar de Comparación de Modelos")

        try:
            models_metrics_for_radar = {}
            for name, res in results.items():
                tm = res.get("test_metrics", {})
                if tm and "error" not in tm:
                    models_metrics_for_radar[name] = tm
            if models_metrics_for_radar:
                fig_radar = plot_model_radar(models_metrics_for_radar, is_classification=(problem_type == "classification"))
                st.plotly_chart(fig_radar, use_container_width=True)
        except Exception as exc:
            st.error(f"Error generando radar: {exc}")

        # ------------------------------------------------------------------
        # Improvement #6 — Podium
        # ------------------------------------------------------------------
        st.subheader("🏆 Podio de Modelos")

        try:
            primary_key = "accuracy" if problem_type == "classification" else "r2"
            podium_data = []
            for name, res in results.items():
                tm = res.get("test_metrics", {})
                score = tm.get(primary_key, float("nan"))
                if not np.isnan(score):
                    podium_data.append((name, score))
            podium_data.sort(key=lambda x: -x[1])

            medals = ["🥇", "🥈", "🥉"]
            if podium_data:
                podium_html = '<div class="podium-row">'
                for idx, (m_name, m_score) in enumerate(podium_data[:3]):
                    medal = medals[idx] if idx < len(medals) else "🏅"
                    podium_html += f"""
                    <div class="podium-card">
                        <span class="podium-medal">{medal}</span>
                        <div class="podium-name">{m_name}</div>
                        <div class="podium-score">{m_score*100:.1f}%</div>
                    </div>"""
                podium_html += "</div>"
                st.markdown(podium_html, unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Error generando podio: {exc}")

        # --- Metric cards for best model ---
        best_metrics = results.get(best_name, {}).get("test_metrics", {})
        if best_metrics and "error" not in best_metrics:
            st.subheader(f"🏆 Métricas del Mejor Modelo: {best_name}")
            metric_cols = st.columns(len(best_metrics))
            metric_names = {
                "accuracy": "Exactitud", "precision": "Precisión", "recall": "Recall",
                "f1": "F1-Score", "roc_auc": "AUC-ROC",
                "mae": "MAE", "rmse": "RMSE", "r2": "R²", "adj_r2": "R² Ajustado",
            }
            for i, (k, v) in enumerate(best_metrics.items()):
                metric_cols[i].metric(metric_names.get(k, k), f"{v:.4f}")

        # --- Confusion matrix or residuals ---
        best_model = st.session_state.best_model
        if best_model is not None:
            try:
                if problem_type == "classification":
                    try:
                        _, X_test_disp, _, y_test_disp = train_test_split(
                            X, y, test_size=0.2, random_state=42, stratify=y
                        )
                    except Exception:
                        _, X_test_disp, _, y_test_disp = train_test_split(
                            X, y, test_size=0.2, random_state=42
                        )

                    y_test_pred_disp = y_test_disp
                    best_res = results.get(best_name, {})
                    if best_name == "XGBoost" and best_res.get("label_encoder"):
                        le = best_res["label_encoder"]
                        known = set(le.classes_)
                        y_test_pred_disp = y_test_disp.map(lambda v: le.transform([v])[0] if v in known else -1)

                    from sklearn.metrics import confusion_matrix
                    y_pred_cm = best_model.predict(X_test_disp)
                    labels = sorted(y_test_pred_disp.unique())
                    cm = confusion_matrix(y_test_pred_disp, y_pred_cm, labels=labels)
                    fig_cm = plot_confusion_matrix(cm, [str(l) for l in labels])
                    st.subheader("🗂 Matriz de Confusión (conjunto de prueba)")
                    st.plotly_chart(fig_cm, use_container_width=True)

                else:
                    _, X_test_disp, _, y_test_disp = train_test_split(
                        X, y, test_size=0.2, random_state=42
                    )
                    y_pred_res = best_model.predict(X_test_disp)
                    fig_res = plot_residuals(y_test_disp, y_pred_res)
                    st.subheader("📉 Gráfico de Residuales (conjunto de prueba)")
                    st.plotly_chart(fig_res, use_container_width=True)

            except Exception as exc:
                st.error(f"Error generando gráfico de evaluación: {exc}")

        # ------------------------------------------------------------------
        # Improvement #7 — Interactive Decision Tree + fallback matplotlib
        # ------------------------------------------------------------------
        st.subheader("🌳 Visualización del Árbol de Decisión")

        dt_model = None
        for m_name in ["Árbol de Decisión"]:
            if m_name in results and results[m_name].get("model") is not None:
                dt_model = results[m_name]["model"]
                break

        if dt_model is not None:
            # Try interactive Plotly tree first
            try:
                class_names_tree = None
                if problem_type == "classification":
                    class_names_tree = sorted(y.unique())
                fig_int_tree = plot_interactive_tree(dt_model, feature_names_out, class_names_tree, max_depth=4)
                st.plotly_chart(fig_int_tree, use_container_width=True)
            except Exception as exc_interactive:
                st.warning(f"Árbol interactivo no disponible: {exc_interactive}. Mostrando vista estática.")
                try:
                    class_names = None
                    if problem_type == "classification":
                        class_names = sorted(y.unique())
                    fig_tree = plot_decision_tree(dt_model, feature_names_out, class_names, max_depth=4)
                    st.pyplot(fig_tree)
                except Exception as exc_static:
                    st.error(f"No se pudo visualizar el árbol: {exc_static}")
        else:
            st.info("El Árbol de Decisión no está disponible para visualización.")

        # --- Feature importances ---
        for imp_model_name in ["Bosque Aleatorio", "XGBoost"]:
            if imp_model_name in results and results[imp_model_name].get("model") is not None:
                try:
                    imp_df = get_feature_importances(results[imp_model_name]["model"], feature_names_out)
                    fig_imp = plot_feature_importance(imp_df, title=f"Importancia de Características — {imp_model_name}")
                    st.subheader(f"📌 Importancia de Características — {imp_model_name}")
                    st.plotly_chart(fig_imp, use_container_width=True)
                except Exception as exc:
                    st.error(f"Error en importancias de {imp_model_name}: {exc}")

        # --- Hyperparameter table ---
        st.subheader("🔩 Mejores Hiperparámetros por Modelo")
        hp_rows = []
        for name, res in results.items():
            params = res.get("best_params", {})
            hp_rows.append({
                "Modelo": name,
                "Hiperparámetros": str(params) if params else "Sin ajuste (baseline)",
                "Score CV": round(res.get("cv_score", float("nan")), 4),
            })
        st.dataframe(pd.DataFrame(hp_rows), use_container_width=True)

        # --- Advance button ---
        st.markdown("---")
        if st.button("✅ Avanzar a Ejecutar →", type="primary"):
            st.success(
                f"Modelos entrenados correctamente. Mejor modelo: **{best_name}**. "
                "Navega a **4 · Ejecutar** para ver el reporte completo."
            )
    else:
        st.warning("No se encontraron resultados de modelos. Intenta entrenar de nuevo.")

else:
    st.info(
        "Haz clic en **Entrenar todos los modelos** para iniciar el proceso de construcción. "
        "El entrenamiento puede tomar entre 1 y 5 minutos según el tamaño del dataset."
    )
