"""
pages/4_Ejecutar.py
PACE Step 4 — Ejecución y Resultados
"""

import os
import io
import numpy as np
import pandas as pd
import streamlit as st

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
from utils.models import get_feature_importances, evaluate_model
from utils.visualizations import (
    plot_roc_curve,
    plot_residuals,
    plot_elbow_curve,
    plot_feature_importance,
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

if eval_results and "error" not in eval_results:
    metric_cols = st.columns(min(len(eval_results), 5))
    for i, (k, v) in enumerate(eval_results.items()):
        col_idx = i % len(metric_cols)
        metric_cols[col_idx].metric(
            label=metric_names_es.get(k, k),
            value=f"{v:.4f}" if isinstance(v, float) else str(v),
        )
else:
    # Re-evaluate on test set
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
# 4. SHAP values
# ------------------------------------------------------------------
st.subheader("4. Interpretabilidad — Valores SHAP")

n_rows = X.shape[0] if X is not None else 0

if n_rows < 10000:
    with st.spinner("Calculando valores SHAP… (puede tomar un momento para datasets grandes)"):
        try:
            import shap
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            # Use TreeExplainer for tree-based models, LinearExplainer otherwise
            if hasattr(best_model, "feature_importances_"):
                explainer = shap.TreeExplainer(best_model)
            else:
                explainer = shap.LinearExplainer(best_model, X_train)

            shap_values = explainer.shap_values(X_test[:200])

            # For multi-class, take mean absolute across classes
            if isinstance(shap_values, list):
                shap_arr = np.mean(np.abs(np.array(shap_values)), axis=0)
            else:
                shap_arr = shap_values

            fig_shap, ax_shap = plt.subplots(figsize=(10, 6))
            shap.summary_plot(
                shap_arr,
                X_test[:200],
                feature_names=feature_names_out,
                show=False,
                max_display=15,
                plot_type="bar" if isinstance(shap_values, list) else "dot",
            )
            ax_shap = plt.gca()
            ax_shap.set_title("SHAP — Importancia Global de Características", fontsize=12)
            plt.tight_layout()
            st.pyplot(fig_shap)
            plt.close(fig_shap)

            st.info(
                "ℹ️ Los valores SHAP muestran el impacto de cada característica en la predicción "
                "del modelo. Barras más largas = mayor impacto promedio en las predicciones."
            )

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

# ------------------------------------------------------------------
# 5. Clinical interpretation
# ------------------------------------------------------------------
st.subheader("5. Interpretación Clínica")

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
# 6. Next steps
# ------------------------------------------------------------------
st.subheader("6. Próximos Pasos Recomendados")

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
# 7. Downloads
# ------------------------------------------------------------------
st.subheader("7. Descargas")

col_dl1, col_dl2 = st.columns(2)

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
        from jinja2 import Template

        metrics_html = "".join(
            f"<tr><td>{metric_names_es.get(k, k)}</td><td><strong>{v:.4f}</strong></td></tr>"
            for k, v in (eval_results or {}).items()
            if isinstance(v, float)
        )

        imp_df_rep = get_feature_importances(best_model, feature_names_out)
        importances_html = "".join(
            f"<tr><td>{row['feature']}</td><td>{row['importance']:.6f}</td></tr>"
            for _, row in imp_df_rep.head(15).iterrows()
        )

        elbow_html = (
            f"<p>Punto del codo detectado en <strong>n_estimators = {elbow_point}</strong>.</p>"
            if elbow_point else "<p>No disponible.</p>"
        )

        html_template = Template("""
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Reporte Clínico PACE</title>
    <style>
        body { font-family: -apple-system, sans-serif; max-width: 900px; margin: 40px auto;
               padding: 0 20px; color: #1a1a2e; }
        h1 { color: #0077B6; border-bottom: 3px solid #00B4D8; padding-bottom: 10px; }
        h2 { color: #0077B6; margin-top: 30px; }
        table { border-collapse: collapse; width: 100%; margin: 15px 0; }
        th { background: #0077B6; color: white; padding: 10px; text-align: left; }
        td { padding: 8px 10px; border-bottom: 1px solid #E0F0F7; }
        tr:hover td { background: #F0F9FF; }
        .disclaimer { background: #FFF8E1; border: 1px solid #FFD54F; border-radius: 8px;
                      padding: 12px 16px; font-size: 0.9rem; color: #5D4037; margin: 20px 0; }
        .badge { background: linear-gradient(90deg, #0077B6, #00B4D8); color: white;
                 padding: 4px 12px; border-radius: 20px; font-size: 0.85rem; display: inline-block; }
        footer { margin-top: 50px; color: #888; font-size: 0.8rem; text-align: center; }
    </style>
</head>
<body>
    <h1>🏥 Reporte Clínico — Framework PACE</h1>

    <div class="disclaimer">
        ⚠️ <strong>Aviso Legal:</strong> Este análisis es solo para fines educativos/investigación.
        No reemplaza el criterio médico profesional.
    </div>

    <h2>Mejor Modelo <span class="badge">⭐ {{ model_name }}</span></h2>
    <p>Contexto clínico: <strong>{{ clinical_context }}</strong> |
       Variable objetivo: <strong>{{ target_col }}</strong> |
       Tipo de problema: <strong>{{ problem_type }}</strong></p>

    <h2>Métricas de Rendimiento</h2>
    <table>
        <tr><th>Métrica</th><th>Valor</th></tr>
        {{ metrics_html }}
    </table>

    <h2>Técnica del Codo</h2>
    {{ elbow_html }}

    <h2>Importancia de Características (Top 15)</h2>
    <table>
        <tr><th>Característica</th><th>Importancia</th></tr>
        {{ importances_html }}
    </table>

    <h2>Próximos Pasos Recomendados</h2>
    <ol>
        {% for step in steps %}
        <li>{{ step }}</li>
        {% endfor %}
    </ol>

    <footer>
        Generado por la Plataforma de Análisis Clínico PACE · Solo para uso educativo e investigación
    </footer>
</body>
</html>
        """)

        html_report = html_template.render(
            model_name=best_model_name,
            clinical_context=clinical_context,
            target_col=target_col,
            problem_type="Clasificación" if problem_type == "classification" else "Regresión",
            metrics_html=metrics_html,
            importances_html=importances_html,
            elbow_html=elbow_html,
            steps=steps,
        )

        st.download_button(
            label="⬇️ Descargar reporte (.html)",
            data=html_report.encode("utf-8"),
            file_name="reporte_pace_clinico.html",
            mime="text/html",
        )
        st.caption("Abre el archivo .html en cualquier navegador para ver el reporte completo.")

    except Exception as exc:
        st.error(f"Error generando reporte HTML: {exc}")

# ------------------------------------------------------------------
# 8. Reset
# ------------------------------------------------------------------
st.markdown("---")
if st.button("🔄 Reiniciar análisis", type="secondary"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()
