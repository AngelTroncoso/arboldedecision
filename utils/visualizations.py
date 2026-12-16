"""
utils/visualizations.py
Reusable chart functions using Plotly and Matplotlib/Seaborn.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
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
        color_discrete_sequence=["#0077B6"],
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
            line=dict(color="#00B4D8", width=2),
            name="KDE",
        ))
    except Exception:
        pass
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="system-ui, sans-serif", size=12),
        margin=dict(t=40, b=30, l=30, r=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Correlation heatmap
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
    )
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=11),
        margin=dict(t=50, b=30, l=10, r=10),
    )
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
        cmap=["#E0F7FF", "#0077B6"],
        cbar=True,
        ax=ax,
        linewidths=0,
        yticklabels=True,
        xticklabels=False,
    )
    ax.set_title("Patrón de Valores Faltantes", fontsize=12, pad=10)
    ax.set_ylabel("Columnas")
    ax.set_xlabel("Filas (muestras)")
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
        color_discrete_sequence=px.colors.sequential.Blues_r,
        text="Frecuencia",
    )
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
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
        color_continuous_scale=["#90E0EF", "#0077B6"],
        labels={"importance": "Importancia", "feature": "Característica"},
        text=top["importance"].round(4),
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        coloraxis_showscale=False,
        margin=dict(t=50, b=30, l=10, r=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm, labels):
    """Annotated confusion matrix heatmap (Plotly)."""
    text = [[str(v) for v in row] for row in cm]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        title="Matriz de Confusión",
        text_auto=True,
        labels={"x": "Predicho", "y": "Real"},
    )
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=50, b=30),
    )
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
        line=dict(color="#0077B6", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Azar",
        line=dict(color="#BBBBBB", dash="dash"),
    ))
    fig.update_layout(
        title="Curva ROC",
        xaxis_title="Tasa de Falsos Positivos",
        yaxis_title="Tasa de Verdaderos Positivos",
        plot_bgcolor="white",
        paper_bgcolor="white",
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
        color_discrete_sequence=["#0077B6"],
        opacity=0.6,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#E63946", line_width=1.5)
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=50, b=40),
    )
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
        line=dict(color="#0077B6", width=2.5),
        marker=dict(size=7),
    ))
    fig.add_vline(
        x=elbow_point,
        line_dash="dash",
        line_color="#E63946",
        annotation_text=f"Codo: {elbow_point}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Técnica del Codo — Número Óptimo de Árboles",
        xaxis_title="Número de Estimadores",
        yaxis_title=metric_name,
        plot_bgcolor="white",
        paper_bgcolor="white",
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
    # Train
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes, train_sizes[::-1]]),
        y=np.concatenate([train_mean + train_std, (train_mean - train_std)[::-1]]),
        fill="toself",
        fillcolor="rgba(0,119,182,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=train_sizes, y=train_mean,
        mode="lines+markers",
        name="Entrenamiento",
        line=dict(color="#0077B6", width=2),
    ))
    # Validation
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes, train_sizes[::-1]]),
        y=np.concatenate([val_mean + val_std, (val_mean - val_std)[::-1]]),
        fill="toself",
        fillcolor="rgba(0,180,216,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=train_sizes, y=val_mean,
        mode="lines+markers",
        name="Validación",
        line=dict(color="#00B4D8", width=2),
    ))
    fig.update_layout(
        title="Curva de Aprendizaje",
        xaxis_title="Tamaño del Conjunto de Entrenamiento",
        yaxis_title="Score",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=50, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Decision tree visualization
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
    plt.tight_layout()
    return fig
