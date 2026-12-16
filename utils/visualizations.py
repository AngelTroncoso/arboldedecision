"""
utils/visualizations.py
Reusable chart functions using Plotly and Matplotlib/Seaborn.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------------
# Distribution
# ---------------------------------------------------------------------------

def plot_distribution(series: pd.Series, title: str = "Distribución"):
    """Histogram with KDE overlay using Plotly."""
    clean = series.dropna()
    fig = px.histogram(
        clean,
        nbins=40,
        title=title,
        labels={"value": series.name or "Valor", "count": "Frecuencia"},
        opacity=0.75,
        color_discrete_sequence=["#00d4ff"],
        template="plotly_dark",
    )
    # KDE overlay
    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(clean)
        x_range = np.linspace(clean.min(), clean.max(), 300)
        kde_vals = kde(x_range) * len(clean) * (clean.max() - clean.min()) / 40
        fig.add_trace(go.Scatter(
            x=x_range, y=kde_vals,
            mode="lines",
            line=dict(color="#00ff88", width=2),
            name="KDE",
        ))
    except Exception:
        pass
    fig.update_layout(
        margin=dict(t=40, b=30, l=30, r=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Correlation heatmap (original — kept for backward compat)
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation matrix heatmap for numeric columns (Plotly)."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        fig = go.Figure()
        fig.add_annotation(text="No hay suficientes columnas numéricas.", showarrow=False)
        return fig

    corr = num_df.corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Mapa de Correlaciones",
        aspect="auto",
        template="plotly_dark",
    )
    fig.update_layout(
        margin=dict(t=50, b=30, l=10, r=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Improvement #3 — Interactive Plotly correlation heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap_plotly(df: pd.DataFrame):
    """Interactive Plotly heatmap with hover showing r values."""
    corr = df.select_dtypes(include="number").corr()
    if corr.shape[0] < 2:
        fig = go.Figure()
        fig.add_annotation(text="No hay suficientes columnas numéricas.", showarrow=False)
        return fig
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=list(corr.columns),
        y=list(corr.index),
        colorscale="RdBu",
        zmid=0,
        hovertemplate="%{x} vs %{y}<br>r = %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title="Mapa de Correlaciones (Plotly Interactivo)",
        template="plotly_dark",
        margin=dict(t=50, b=30, l=10, r=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Improvement #3 — 3D Scatter
# ---------------------------------------------------------------------------

def plot_3d_scatter(df: pd.DataFrame, feature_importances: pd.DataFrame, target_col: str):
    """3D scatter of top-3 most important features, colored by target."""
    top3 = feature_importances.head(3)["feature"].tolist()
    # Ensure we have 3 valid columns in the df
    top3 = [f for f in top3 if f in df.columns]
    while len(top3) < 3:
        for c in df.select_dtypes(include="number").columns:
            if c not in top3 and c != target_col:
                top3.append(c)
                if len(top3) == 3:
                    break
    if len(top3) < 3:
        return None

    plot_df = df[top3 + ([target_col] if target_col in df.columns else [])].dropna().copy()
    if target_col in plot_df.columns:
        plot_df[target_col] = plot_df[target_col].astype(str)

    fig = px.scatter_3d(
        plot_df,
        x=top3[0],
        y=top3[1],
        z=top3[2],
        color=target_col if target_col in plot_df.columns else None,
        template="plotly_dark",
        title="Visualización 3D — Top 3 Características",
        opacity=0.75,
        color_discrete_sequence=["#00d4ff", "#00ff88", "#7c3aed", "#ff6b35"],
    )
    fig.update_layout(margin=dict(t=50, b=20, l=0, r=0))
    return fig


# ---------------------------------------------------------------------------
# Improvement #3 — Histogram Plotly
# ---------------------------------------------------------------------------

def plot_histogram_plotly(df: pd.DataFrame, col: str):
    """Interactive histogram for a single column."""
    fig = px.histogram(
        df,
        x=col,
        template="plotly_dark",
        color_discrete_sequence=["#00d4ff"],
        title=f"Distribución — {col}",
        nbins=40,
    )
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


# ---------------------------------------------------------------------------
# Missing value heatmap
# ---------------------------------------------------------------------------

def plot_missing_heatmap(df: pd.DataFrame):
    """Seaborn heatmap of missing value pattern — returns matplotlib Figure."""
    fig, ax = plt.subplots(figsize=(min(len(df.columns) * 0.5 + 2, 16), 4))
    missing_matrix = df.isnull().T.astype(int)
    sns.heatmap(
        missing_matrix,
        cmap=["#0d1224", "#00d4ff"],
        cbar=True,
        ax=ax,
        linewidths=0,
        yticklabels=True,
        xticklabels=False,
    )
    ax.set_title("Patrón de Valores Faltantes", fontsize=12, pad=10)
    ax.set_ylabel("Columnas")
    ax.set_xlabel("Filas (muestras)")
    fig.patch.set_facecolor("#0a0e1a")
    ax.set_facecolor("#0d1224")
    ax.tick_params(colors="#e8f4fd")
    ax.title.set_color("#00d4ff")
    ax.yaxis.label.set_color("#8892a4")
    ax.xaxis.label.set_color("#8892a4")
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Class balance
# ---------------------------------------------------------------------------

def plot_class_balance(series: pd.Series):
    """Bar chart of class counts (Plotly)."""
    counts = series.value_counts().reset_index()
    counts.columns = ["Clase", "Frecuencia"]
    fig = px.bar(
        counts,
        x="Clase",
        y="Frecuencia",
        color="Clase",
        title="Balance de Clases",
        color_discrete_sequence=["#00d4ff", "#00ff88", "#7c3aed", "#ff6b35"],
        text="Frecuencia",
        template="plotly_dark",
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(t=50, b=30),
    )
    return fig


# ---------------------------------------------------------------------------
# Feature importances
# ---------------------------------------------------------------------------

def plot_feature_importance(importances_df: pd.DataFrame, title: str = "Importancia de Características"):
    """Horizontal bar chart of feature importances (Plotly)."""
    top = importances_df.head(20).sort_values("importance", ascending=True)
    fig = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        title=title,
        color="importance",
        color_continuous_scale=["#0d1224", "#00d4ff"],
        labels={"importance": "Importancia", "feature": "Característica"},
        text=top["importance"].round(4),
        template="plotly_dark",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        coloraxis_showscale=False,
        margin=dict(t=50, b=30, l=10, r=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm, labels):
    """Annotated confusion matrix heatmap (Plotly)."""
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        title="Matriz de Confusión",
        text_auto=True,
        labels={"x": "Predicho", "y": "Real"},
        template="plotly_dark",
    )
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


# ---------------------------------------------------------------------------
# ROC curve
# ---------------------------------------------------------------------------

def plot_roc_curve(fpr, tpr, auc_score: float):
    """ROC curve with AUC annotation (Plotly)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        name=f"ROC (AUC = {auc_score:.3f})",
        line=dict(color="#00d4ff", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Azar",
        line=dict(color="#8892a4", dash="dash"),
    ))
    fig.update_layout(
        title="Curva ROC",
        xaxis_title="Tasa de Falsos Positivos",
        yaxis_title="Tasa de Verdaderos Positivos",
        template="plotly_dark",
        legend=dict(x=0.6, y=0.1),
        margin=dict(t=50, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Residuals plot
# ---------------------------------------------------------------------------

def plot_residuals(y_true, y_pred):
    """Residuals vs predicted scatter plot (Plotly)."""
    residuals = np.array(y_true, dtype=float) - np.array(y_pred, dtype=float)
    fig = px.scatter(
        x=y_pred,
        y=residuals,
        labels={"x": "Predichos", "y": "Residuales"},
        title="Residuales vs Predichos",
        color_discrete_sequence=["#00d4ff"],
        opacity=0.6,
        template="plotly_dark",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#ff4444", line_width=1.5)
    fig.update_layout(margin=dict(t=50, b=40))
    return fig


# ---------------------------------------------------------------------------
# Elbow curve
# ---------------------------------------------------------------------------

def plot_elbow_curve(n_estimators_list: list, scores_list: list, elbow_point: int, metric_name: str = "Score"):
    """Line chart with vertical line at elbow point (Plotly)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=n_estimators_list,
        y=scores_list,
        mode="lines+markers",
        name=metric_name,
        line=dict(color="#00d4ff", width=2.5),
        marker=dict(size=7, color="#00ff88"),
    ))
    fig.add_vline(
        x=elbow_point,
        line_dash="dash",
        line_color="#ff4444",
        annotation_text=f"Codo: {elbow_point}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Técnica del Codo — Número Óptimo de Árboles",
        xaxis_title="Número de Estimadores",
        yaxis_title=metric_name,
        template="plotly_dark",
        margin=dict(t=60, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Learning curve
# ---------------------------------------------------------------------------

def plot_learning_curve(train_sizes, train_scores, val_scores):
    """Learning curve with train and validation bands (Plotly)."""
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes, train_sizes[::-1]]),
        y=np.concatenate([train_mean + train_std, (train_mean - train_std)[::-1]]),
        fill="toself",
        fillcolor="rgba(0,212,255,0.1)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=train_sizes, y=train_mean,
        mode="lines+markers",
        name="Entrenamiento",
        line=dict(color="#00d4ff", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes, train_sizes[::-1]]),
        y=np.concatenate([val_mean + val_std, (val_mean - val_std)[::-1]]),
        fill="toself",
        fillcolor="rgba(0,255,136,0.1)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=train_sizes, y=val_mean,
        mode="lines+markers",
        name="Validación",
        line=dict(color="#00ff88", width=2),
    ))
    fig.update_layout(
        title="Curva de Aprendizaje",
        xaxis_title="Tamaño del Conjunto de Entrenamiento",
        yaxis_title="Score",
        template="plotly_dark",
        margin=dict(t=50, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Decision tree visualization (original matplotlib — kept as fallback)
# ---------------------------------------------------------------------------

def plot_decision_tree(model, feature_names: list, class_names=None, max_depth: int = 4):
    """Plot a decision tree using sklearn's plot_tree — returns matplotlib Figure."""
    from sklearn.tree import plot_tree

    fig, ax = plt.subplots(figsize=(min(20, max(10, len(feature_names) * 1.5)), 8))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=[str(c) for c in class_names] if class_names is not None else None,
        filled=True,
        rounded=True,
        max_depth=max_depth,
        ax=ax,
        fontsize=8,
        impurity=False,
    )
    ax.set_title("Árbol de Decisión (primeros niveles)", fontsize=13, pad=12)
    fig.patch.set_facecolor("#0a0e1a")
    ax.set_facecolor("#0d1224")
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Improvement #7 — Interactive Decision Tree (Plotly)
# ---------------------------------------------------------------------------

def plot_interactive_tree(clf, feature_names: list, class_names=None, max_depth: int = 4):
    """Interactive Plotly visualization of a decision tree."""
    try:
        from sklearn.tree._tree import TREE_UNDEFINED
        tree = clf.tree_

        node_x = []
        node_y = []
        node_text = []
        node_color = []
        edge_x = []
        edge_y = []

        total_nodes = tree.node_count

        def recurse(node_id, depth, x_start, x_end):
            if depth > max_depth:
                return
            x = (x_start + x_end) / 2.0
            y = -depth

            n_samples = int(tree.n_node_samples[node_id])
            impurity = float(tree.impurity[node_id])
            feature_id = tree.feature[node_id]

            if feature_id == TREE_UNDEFINED:
                feature_label = "Hoja"
            else:
                feat_idx = int(feature_id)
                feature_label = feature_names[feat_idx] if feat_idx < len(feature_names) else f"F{feat_idx}"

            # majority class
            values = tree.value[node_id][0]
            majority_idx = int(np.argmax(values))
            if class_names is not None and majority_idx < len(class_names):
                majority_class = str(class_names[majority_idx])
            else:
                majority_class = str(majority_idx)

            color = "#00d4ff" if majority_idx == 0 else "#00ff88"

            node_x.append(x)
            node_y.append(y)
            node_text.append(
                f"Samples: {n_samples}<br>Impurity: {impurity:.3f}<br>"
                f"Majority: {majority_class}<br>Feature: {feature_label}"
            )
            node_color.append(color)

            left_child = tree.children_left[node_id]
            right_child = tree.children_right[node_id]

            if left_child != TREE_UNDEFINED:
                child_x = (x_start + x) / 2.0
                child_y = -(depth + 1)
                edge_x.extend([x, child_x, None])
                edge_y.extend([y, child_y, None])
                recurse(left_child, depth + 1, x_start, x)

            if right_child != TREE_UNDEFINED:
                child_x = (x + x_end) / 2.0
                child_y = -(depth + 1)
                edge_x.extend([x, child_x, None])
                edge_y.extend([y, child_y, None])
                recurse(right_child, depth + 1, x, x_end)

        recurse(0, 0, 0.0, 1.0)

        fig = go.Figure()

        # Edges
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            mode="lines",
            line=dict(color="rgba(0,212,255,0.3)", width=1.5),
            hoverinfo="none",
            showlegend=False,
        ))

        # Nodes
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            marker=dict(
                color=node_color,
                size=18,
                line=dict(color="#0a0e1a", width=2),
            ),
            text=[f"N{i}" for i in range(len(node_x))],
            textposition="middle center",
            hovertext=node_text,
            hoverinfo="text",
            showlegend=False,
        ))

        fig.update_layout(
            title="Árbol de Decisión Interactivo",
            template="plotly_dark",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(t=60, b=20, l=20, r=20),
            height=500,
        )
        return fig

    except Exception as exc:
        fig = go.Figure()
        fig.add_annotation(text=f"Error al generar árbol interactivo: {exc}", showarrow=False)
        fig.update_layout(template="plotly_dark")
        return fig


# ---------------------------------------------------------------------------
# Improvement #6 — Model Radar Chart
# ---------------------------------------------------------------------------

def plot_model_radar(models_metrics: dict, is_classification: bool = True):
    """
    Radar chart comparing multiple models.
    models_metrics: {model_name: {metric: value, ...}}
    """
    _neon = ["#00d4ff", "#00ff88", "#7c3aed", "#ff6b35"]

    if is_classification:
        axes = ["Accuracy", "F1", "Precision", "Recall", "ROC_AUC"]
        metric_keys = ["accuracy", "f1", "precision", "recall", "roc_auc"]
    else:
        axes = ["R2", "MAE_inv", "RMSE_inv", "Explained_Var"]
        metric_keys = ["r2", "mae_inv", "rmse_inv", "explained_variance"]

    fig = go.Figure()

    for idx, (model_name, metrics) in enumerate(models_metrics.items()):
        values = []
        for mk in metric_keys:
            if mk == "mae_inv":
                # Invert MAE: normalize by max MAE across all models, then 1 - normalized
                raw_mae = metrics.get("mae", None)
                if raw_mae is None or (isinstance(raw_mae, float) and np.isnan(raw_mae)):
                    values.append(0.0)
                else:
                    # Gather all MAE values to find max for normalization
                    all_maes = [m.get("mae", 0) for m in models_metrics.values()
                                if m.get("mae") is not None and not np.isnan(m.get("mae", float("nan")))]
                    max_mae = max(all_maes) if all_maes else 1.0
                    if max_mae == 0:
                        max_mae = 1.0
                    values.append(max(0.0, min(1.0, 1.0 - raw_mae / max_mae)))
            elif mk == "rmse_inv":
                raw_rmse = metrics.get("rmse", None)
                if raw_rmse is None or (isinstance(raw_rmse, float) and np.isnan(raw_rmse)):
                    values.append(0.0)
                else:
                    all_rmses = [m.get("rmse", 0) for m in models_metrics.values()
                                 if m.get("rmse") is not None and not np.isnan(m.get("rmse", float("nan")))]
                    max_rmse = max(all_rmses) if all_rmses else 1.0
                    if max_rmse == 0:
                        max_rmse = 1.0
                    values.append(max(0.0, min(1.0, 1.0 - raw_rmse / max_rmse)))
            elif mk == "explained_variance":
                # Try r2 as proxy if explained_variance not present
                v = metrics.get("explained_variance", metrics.get("r2", 0.0))
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    v = 0.0
                values.append(max(0.0, min(1.0, float(v))))
            else:
                v = metrics.get(mk, 0.0)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    v = 0.0
                values.append(max(0.0, min(1.0, float(v))))

        values_norm_closed = values + [values[0]]  # close the polygon

        color = _neon[idx % len(_neon)]
        # Build a valid rgba fill color
        rgba_map = {
            "#00d4ff": "rgba(0,212,255,0.15)",
            "#00ff88": "rgba(0,255,136,0.15)",
            "#7c3aed": "rgba(124,58,237,0.15)",
            "#ff6b35": "rgba(255,107,53,0.15)",
        }
        fill_color = rgba_map.get(color, "rgba(0,212,255,0.15)")

        fig.add_trace(go.Scatterpolar(
            r=values_norm_closed,
            theta=axes + [axes[0]],
            fill="toself",
            fillcolor=fill_color,
            line=dict(color=color, width=2),
            name=model_name,
            opacity=0.85,
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            bgcolor="rgba(13,18,36,0.9)",
        ),
        template="plotly_dark",
        title="Comparación de Modelos — Radar",
        showlegend=True,
        margin=dict(t=60, b=40, l=40, r=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Improvement #8 — SHAP bar chart
# ---------------------------------------------------------------------------

def plot_shap_bar(shap_values, feature_names: list):
    """Horizontal bar chart of mean |SHAP| values."""
    try:
        if hasattr(shap_values, "values"):
            vals = shap_values.values
        else:
            vals = np.array(shap_values)

        if vals.ndim == 3:
            vals = np.mean(np.abs(vals), axis=0)

        mean_abs = np.abs(vals).mean(axis=0)

        # Align lengths
        n = min(len(mean_abs), len(feature_names))
        mean_abs = mean_abs[:n]
        feat_names = list(feature_names)[:n]

        order = np.argsort(mean_abs)
        fig = go.Figure(go.Bar(
            x=mean_abs[order],
            y=[feat_names[i] for i in order],
            orientation="h",
            marker_color="#00d4ff",
        ))
        fig.update_layout(
            title="Importancia SHAP — Media |SHAP|",
            xaxis_title="Mean |SHAP value|",
            template="plotly_dark",
            margin=dict(t=50, b=40, l=10, r=20),
        )
        return fig
    except Exception as exc:
        fig = go.Figure()
        fig.add_annotation(text=f"Error SHAP bar: {exc}", showarrow=False)
        fig.update_layout(template="plotly_dark")
        return fig


# ---------------------------------------------------------------------------
# Improvement #12 — DNA spinner helper
# ---------------------------------------------------------------------------

def show_spinner(message: str = "Procesando..."):
    """Renders a CSS DNA spinner with a message via st.markdown."""
    return st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:1rem;padding:1rem;">
          <div class="dna-spinner"></div>
          <span style="color:#00d4ff;font-family:'Orbitron',sans-serif;">{message}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
