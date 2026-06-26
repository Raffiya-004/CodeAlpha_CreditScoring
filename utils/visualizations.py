"""
Visualization Utilities
========================
Provides plotting functions for model evaluation and dataset exploration.
All functions return matplotlib Figure objects for Streamlit rendering.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc


# --- Color Palette ---
COLORS = {
    'primary': '#00d4aa',
    'secondary': '#0ea5e9',
    'accent': '#8b5cf6',
    'danger': '#ef4444',
    'success': '#22c55e',
    'warning': '#f59e0b',
    'bg_dark': '#0f0f23',
    'bg_card': '#1a1a3e',
    'text': '#e2e8f0',
    'text_muted': '#94a3b8',
    'grid': '#2a2a4a',
}

MODEL_COLORS = {
    'Logistic Regression': '#00d4aa',
    'Decision Tree': '#0ea5e9',
    'Random Forest': '#8b5cf6',
}


def _style_axis(ax):
    """Apply consistent dark theme styling to axes."""
    ax.set_facecolor(COLORS['bg_dark'])
    ax.tick_params(colors=COLORS['text'], labelsize=10)
    ax.xaxis.label.set_color(COLORS['text'])
    ax.yaxis.label.set_color(COLORS['text'])
    ax.title.set_color(COLORS['text'])
    for spine in ax.spines.values():
        spine.set_color(COLORS['grid'])


def plot_confusion_matrix(y_true, y_pred, model_name='Model'):
    """
    Plot a styled confusion matrix heatmap.
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    model_name : str
        Name of the model for the title.
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(COLORS['bg_dark'])
    
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='YlGnBu',
        xticklabels=['Not Creditworthy', 'Creditworthy'],
        yticklabels=['Not Creditworthy', 'Creditworthy'],
        ax=ax, linewidths=2, linecolor=COLORS['bg_dark'],
        annot_kws={'size': 16, 'weight': 'bold'},
        cbar_kws={'shrink': 0.8}
    )
    
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_name} — Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
    _style_axis(ax)
    ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    return fig


def plot_roc_curve(y_true, y_proba, model_name='Model'):
    """
    Plot ROC curve with AUC score annotation.
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_proba : array-like
        Predicted probabilities for the positive class.
    model_name : str
        Name of the model for the title.
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    color = MODEL_COLORS.get(model_name, COLORS['primary'])
    
    fig, ax = plt.subplots(figsize=(7, 5.5))
    fig.patch.set_facecolor(COLORS['bg_dark'])
    
    # Fill area under curve
    ax.fill_between(fpr, tpr, alpha=0.15, color=color)
    
    # ROC curve
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f'{model_name} (AUC = {roc_auc:.4f})')
    
    # Diagonal reference line
    ax.plot([0, 1], [0, 1], color=COLORS['text_muted'], lw=1.5, linestyle='--', alpha=0.6, label='Random Classifier')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_name} — ROC Curve', fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=11, facecolor=COLORS['bg_card'],
              edgecolor=COLORS['grid'], labelcolor=COLORS['text'])
    ax.grid(True, alpha=0.15, color=COLORS['grid'])
    _style_axis(ax)
    
    plt.tight_layout()
    return fig


def plot_roc_curves_comparison(results):
    """
    Plot multiple ROC curves on the same axes for model comparison.
    
    Parameters
    ----------
    results : dict
        Dictionary mapping model_name -> {'y_test': ..., 'y_proba': ...}
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(COLORS['bg_dark'])
    
    for model_name, data in results.items():
        fpr, tpr, _ = roc_curve(data['y_test'], data['y_proba'])
        roc_auc = auc(fpr, tpr)
        color = MODEL_COLORS.get(model_name, COLORS['primary'])
        ax.plot(fpr, tpr, color=color, lw=2.5, label=f'{model_name} (AUC = {roc_auc:.4f})')
        ax.fill_between(fpr, tpr, alpha=0.08, color=color)
    
    ax.plot([0, 1], [0, 1], color=COLORS['text_muted'], lw=1.5, linestyle='--', alpha=0.6)
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title('ROC Curve Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=11, facecolor=COLORS['bg_card'],
              edgecolor=COLORS['grid'], labelcolor=COLORS['text'])
    ax.grid(True, alpha=0.15, color=COLORS['grid'])
    _style_axis(ax)
    
    plt.tight_layout()
    return fig


def plot_feature_importance(model, feature_names, model_name='Model', top_n=12):
    """
    Plot feature importance as a horizontal bar chart.
    
    Uses model coefficients for Logistic Regression, and
    feature_importances_ for tree-based models.
    
    Parameters
    ----------
    model : sklearn estimator
        Trained model.
    feature_names : list
        List of feature names.
    model_name : str
        Name of the model for the title.
    top_n : int
        Number of top features to display.
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    # Get importance values
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return None
    
    # Sort and take top N
    indices = np.argsort(importances)[-top_n:]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    color = MODEL_COLORS.get(model_name, COLORS['primary'])
    
    fig, ax = plt.subplots(figsize=(8, max(5, top_n * 0.45)))
    fig.patch.set_facecolor(COLORS['bg_dark'])
    
    # Create gradient colors
    n = len(sorted_importances)
    colors = [plt.cm.colors.to_hex(
        plt.cm.colors.to_rgba(color, alpha=0.4 + 0.6 * (i / max(n - 1, 1)))
    ) for i in range(n)]
    
    bars = ax.barh(range(n), sorted_importances, color=colors, edgecolor='none', height=0.7)
    
    ax.set_yticks(range(n))
    ax.set_yticklabels(sorted_features, fontsize=11)
    ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_name} — Feature Importance', fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, axis='x', alpha=0.15, color=COLORS['grid'])
    _style_axis(ax)
    
    # Add value labels
    for bar, val in zip(bars, sorted_importances):
        ax.text(bar.get_width() + max(sorted_importances) * 0.02, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', ha='left', fontsize=9, color=COLORS['text_muted'])
    
    plt.tight_layout()
    return fig


def plot_dataset_distributions(df, target_col='creditworthy'):
    """
    Plot distribution charts for key dataset features.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    target_col : str
        Name of the target column.
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    plot_cols = [c for c in numeric_cols if c != target_col][:8]
    
    n_cols = 2
    n_rows = (len(plot_cols) + 1) // 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 3.5))
    fig.patch.set_facecolor(COLORS['bg_dark'])
    axes = axes.flatten()
    
    for i, col in enumerate(plot_cols):
        ax = axes[i]
        ax.set_facecolor(COLORS['bg_dark'])
        
        # Plot distribution for each class
        for label, color, name in [(0, COLORS['danger'], 'Not Creditworthy'),
                                    (1, COLORS['success'], 'Creditworthy')]:
            subset = df[df[target_col] == label][col].dropna()
            ax.hist(subset, bins=25, alpha=0.55, color=color, label=name, edgecolor='none')
        
        ax.set_title(col.replace('_', ' ').title(), fontsize=12, fontweight='bold', color=COLORS['text'])
        ax.legend(fontsize=8, facecolor=COLORS['bg_card'], edgecolor=COLORS['grid'], labelcolor=COLORS['text'])
        ax.grid(True, alpha=0.1, color=COLORS['grid'])
        _style_axis(ax)
    
    # Hide extra axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle('Feature Distributions by Creditworthiness', fontsize=16, fontweight='bold',
                 color=COLORS['text'], y=1.02)
    plt.tight_layout()
    return fig


def plot_target_distribution(df, target_col='creditworthy'):
    """
    Plot the target variable distribution as a styled bar chart.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    target_col : str
        Name of the target column.
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    counts = df[target_col].value_counts().sort_index()
    labels = ['Not Creditworthy', 'Creditworthy']
    colors = [COLORS['danger'], COLORS['success']]
    
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor(COLORS['bg_dark'])
    
    bars = ax.bar(labels, counts.values, color=colors, edgecolor='none', width=0.5)
    
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.02,
                f'{count}\n({count / len(df) * 100:.1f}%)',
                ha='center', va='bottom', fontsize=12, fontweight='bold', color=COLORS['text'])
    
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title('Target Variable Distribution', fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, axis='y', alpha=0.15, color=COLORS['grid'])
    _style_axis(ax)
    
    plt.tight_layout()
    return fig


def plot_correlation_heatmap(df, target_col='creditworthy'):
    """
    Plot a correlation heatmap for numeric features.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    target_col : str
        Name of the target column.
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor(COLORS['bg_dark'])
    
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, square=True, linewidths=1, linecolor=COLORS['bg_dark'],
                ax=ax, annot_kws={'size': 8},
                cbar_kws={'shrink': 0.8})
    
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=15)
    _style_axis(ax)
    ax.tick_params(labelsize=9)
    
    plt.tight_layout()
    return fig


def plot_metrics_comparison(metrics_dict):
    """
    Plot a grouped bar chart comparing model metrics.
    
    Parameters
    ----------
    metrics_dict : dict
        {model_name: {metric_name: value, ...}, ...}
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    models = list(metrics_dict.keys())
    if not models:
        return None
    
    metric_names = list(metrics_dict[models[0]].keys())
    x = np.arange(len(metric_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.patch.set_facecolor(COLORS['bg_dark'])
    
    for i, model in enumerate(models):
        values = [metrics_dict[model][m] for m in metric_names]
        color = MODEL_COLORS.get(model, COLORS['primary'])
        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width * 0.9, label=model, color=color, edgecolor='none', alpha=0.85)
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8, color=COLORS['text'], fontweight='bold')
    
    ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.legend(fontsize=11, facecolor=COLORS['bg_card'], edgecolor=COLORS['grid'], labelcolor=COLORS['text'])
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis='y', alpha=0.15, color=COLORS['grid'])
    _style_axis(ax)
    
    plt.tight_layout()
    return fig
