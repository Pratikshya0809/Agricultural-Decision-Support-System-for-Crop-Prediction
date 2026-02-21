"""
utils/visualizations.py
========================
Matplotlib chart generators — all return Figure objects for Streamlit.

Module  : Introduction to Artificial Intelligence (STW5000CEM)
College : Softwarica College of IT & E-Commerce / Coventry University
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import RandomForestClassifier

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FEATURE_LABELS  = {
    "N"          : "Nitrogen (N)",
    "P"          : "Phosphorus (P)",
    "K"          : "Potassium (K)",
    "temperature": "Temperature",
    "humidity"   : "Humidity",
    "ph"         : "Soil pH",
    "rainfall"   : "Rainfall",
}
TARGET_COLUMN = "label"
PALETTE = plt.cm.tab20


# ─────────────────────────────────────────────────────────────
def plot_feature_importance(model: RandomForestClassifier) -> plt.Figure:
    """Horizontal bar chart of Random Forest feature importances."""
    importances = model.feature_importances_
    indices     = np.argsort(importances)
    feat_labels = [FEATURE_LABELS[FEATURE_COLUMNS[i]] for i in indices]
    feat_vals   = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors  = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(feat_labels)))
    bars    = ax.barh(feat_labels, feat_vals, color=colors, edgecolor="#ccc", height=0.6)

    ax.set_xlabel("Mean Decrease in Impurity (Gini Importance)", fontsize=11)
    ax.set_title("Feature Importance – Random Forest Classifier", fontsize=13, pad=10)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_xlim(0, feat_vals.max() * 1.18)

    for bar, val in zip(bars, feat_vals):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9, color="#333")

    fig.patch.set_facecolor("#f9fbf9")
    ax.set_facecolor("#f9fbf9")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray, class_names: list) -> plt.Figure:
    """Annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(15, 12))
    im      = ax.imshow(cm, interpolation="nearest", cmap="YlGn")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
    ax.set_ylabel("True Label", fontsize=12, labelpad=10)
    ax.set_title("Confusion Matrix – Crop Prediction Model", fontsize=14, pad=12)

    thresh = cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=7, color="white" if cm[i, j] > thresh else "#333")

    fig.patch.set_facecolor("#f9fbf9")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
def plot_class_distribution(df: pd.DataFrame) -> plt.Figure:
    """Horizontal bar chart of crop class sample counts."""
    counts = df[TARGET_COLUMN].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors  = PALETTE(np.linspace(0, 1, len(counts)))
    ax.barh(counts.index, counts.values, color=colors, edgecolor="#ccc", height=0.7)
    ax.set_xlabel("Number of Samples", fontsize=11)
    ax.set_title("Crop Class Distribution in Dataset", fontsize=13, pad=10)
    for i, v in enumerate(counts.values):
        ax.text(v + 0.3, i, str(v), va="center", fontsize=9, color="#444")
    fig.patch.set_facecolor("#f9fbf9")
    ax.set_facecolor("#f9fbf9")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Pearson correlation heatmap for all numeric features."""
    corr    = df[FEATURE_COLUMNS].corr()
    labels  = [FEATURE_LABELS[c] for c in FEATURE_COLUMNS]
    n       = len(labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    im      = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("Feature Correlation Matrix", fontsize=13, pad=10)

    for i in range(n):
        for j in range(n):
            c = corr.values[i, j]
            ax.text(j, i, f"{c:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if abs(c) > 0.6 else "#333")

    fig.patch.set_facecolor("#f9fbf9")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
def plot_model_comparison(comparison_results: list) -> plt.Figure:
    """Grouped bar chart comparing Accuracy, F1, Precision, Recall across models."""
    import pandas as pd

    df   = pd.DataFrame(comparison_results)
    mods = df["Model"].tolist()
    metrics = ["Accuracy", "F1-Score", "Precision", "Recall"]
    x    = np.arange(len(mods))
    w    = 0.18
    cols = ["#40916c", "#52b788", "#95d5b2", "#d8f3dc"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (metric, color) in enumerate(zip(metrics, cols)):
        vals = df[metric].values
        bars = ax.bar(x + i * w - 1.5 * w, vals, w, label=metric,
                      color=color, edgecolor="#888")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(mods, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 115)
    ax.set_title("Model Comparison – Random Forest vs Decision Tree vs KNN", fontsize=13, pad=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    fig.patch.set_facecolor("#f9fbf9")
    ax.set_facecolor("#f9fbf9")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
def plot_cv_scores(cv_scores: np.ndarray) -> plt.Figure:
    """Bar chart of per-fold cross-validation accuracy scores."""
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    colors = ["#40916c" if s >= cv_scores.mean() else "#95d5b2" for s in cv_scores]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(folds, cv_scores * 100, color=colors, edgecolor="#888", width=0.5)

    # Mean line
    ax.axhline(cv_scores.mean() * 100, color="#1b4332", linestyle="--",
               linewidth=1.5, label=f"Mean = {cv_scores.mean()*100:.2f}%")

    for bar, s in zip(bars, cv_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"{s*100:.2f}%", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_ylim(max(0, cv_scores.min() * 100 - 5), 105)
    ax.set_title("5-Fold Cross-Validation Accuracy per Fold", fontsize=12, pad=8)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    fig.patch.set_facecolor("#f9fbf9")
    ax.set_facecolor("#f9fbf9")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
def plot_feature_boxplot(df: pd.DataFrame, feature: str, top_n: int = 8) -> plt.Figure:
    """Boxplot of a feature across the top-N most common crop classes."""
    top_crops   = df[TARGET_COLUMN].value_counts().head(top_n).index.tolist()
    df_filtered = df[df[TARGET_COLUMN].isin(top_crops)]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    groups  = [df_filtered[df_filtered[TARGET_COLUMN] == c][feature].values
               for c in top_crops]
    bp = ax.boxplot(groups, labels=top_crops, patch_artist=True,
                    medianprops=dict(color="#1b4332", linewidth=2))

    colors = PALETTE(np.linspace(0, 1, len(top_crops)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xlabel("Crop", fontsize=11)
    ax.set_ylabel(FEATURE_LABELS.get(feature, feature), fontsize=11)
    ax.set_title(f"{FEATURE_LABELS.get(feature, feature)} Distribution by Crop (Top {top_n})",
                 fontsize=12, pad=8)
    plt.xticks(rotation=25, ha="right")
    fig.patch.set_facecolor("#f9fbf9")
    ax.set_facecolor("#f9fbf9")
    fig.tight_layout()
    return fig
