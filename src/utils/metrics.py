"""
src/utils/metrics.py
--------------------
All evaluation metrics and plot generation in one place.

Metrics we compute (and why each matters for medical AI):
    - Accuracy   : Overall correct predictions (misleading with imbalanced data)
    - Precision  : Of all "Pneumonia" predictions, how many were right?
    - Recall     : Of all actual Pneumonia cases, how many did we catch?
                   ← MOST IMPORTANT in medical context (missing cases = dangerous)
    - F1 Score   : Harmonic mean of Precision and Recall (balanced measure)
    - AUC-ROC    : Model's ability to discriminate between classes at all thresholds
    - Confusion  : Full breakdown of TP, TN, FP, FN
      Matrix
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend for saving files
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

from configs.config import CLASSES, PLOTS_DIR, RESULTS_DIR


# ─── Metric computation ───────────────────────────────────────────────────────

def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                        y_prob: np.ndarray = None) -> dict:
    """
    Compute all classification metrics.

    Args:
        y_true : Ground truth labels (0/1)
        y_pred : Predicted labels (0/1)
        y_prob : Predicted probabilities for class 1 (Pneumonia) — needed for AUC

    Returns:
        dict of all metrics (all values are Python floats, safe to serialize)
    """
    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        metrics["auc_roc"] = roc_auc_score(y_true, y_prob)

    metrics["report"] = classification_report(y_true, y_pred, target_names=CLASSES)

    return metrics


def print_metrics(metrics: dict, model_name: str = "Model"):
    """Pretty-print a metrics dict to console."""
    print(f"\n{'═' * 50}")
    print(f"  {model_name.upper()} RESULTS")
    print(f"{'─' * 50}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}  ← clinical sensitivity")
    print(f"  F1 Score  : {metrics['f1']:.4f}")
    if "auc_roc" in metrics:
        print(f"  AUC-ROC   : {metrics['auc_roc']:.4f}")
    print(f"{'─' * 50}")
    print(f"\nDetailed Classification Report:\n{metrics['report']}")
    print("═" * 50)


# ─── Plot: Confusion Matrix ───────────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          model_name: str = "ResNet-50",
                          save: bool = True) -> np.ndarray:
    """
    Plot and optionally save a confusion matrix heatmap.

    The plot includes both raw counts AND percentages so the evaluator
    can see absolute numbers and proportions at the same time.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES,
                ax=axes[0], linewidths=0.5, cbar=True)
    axes[0].set_title("Raw Counts")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # Percentages
    annot = np.array([[f"{v:.1f}%" for v in row] for row in cm_pct])
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES,
                ax=axes[1], linewidths=0.5, cbar=True,
                vmin=0, vmax=100)
    axes[1].set_title("Row Percentages")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    # Clinical annotations
    tn, fp, fn, tp = cm.ravel()
    clinical_note = (
        f"TP={tp} (caught pneumonia)   FN={fn} (missed pneumonia — dangerous!)\n"
        f"TN={tn} (correct normal)     FP={fp} (false alarm)"
    )
    fig.text(0.5, -0.02, clinical_note, ha="center", fontsize=9,
             style="italic", color="darkred")

    plt.tight_layout()

    if save:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        path = PLOTS_DIR / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"  Saved → {path}")

    return cm


# ─── Plot: ROC Curve ──────────────────────────────────────────────────────────

def plot_roc_curve(y_true: np.ndarray, y_prob_dict: dict,
                   save: bool = True) -> None:
    """
    Plot ROC curves for multiple models on the same axes.

    Args:
        y_true      : Ground truth labels
        y_prob_dict : {'Model Name': y_prob_array, ...}
                      y_prob should be probability of class 1 (Pneumonia)
        save        : Save figure to disk
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#185FA5", "#D85A30", "#1D9E75", "#7F77DD"]
    for (name, y_prob), color in zip(y_prob_dict.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{name}  (AUC = {auc:.3f})", color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")

    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("ROC Curve — Model Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(alpha=0.3)

    plt.tight_layout()

    if save:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        path = PLOTS_DIR / "roc_curve_comparison.png"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"  Saved → {path}")

    plt.close()


# ─── Plot: Learning Curves ────────────────────────────────────────────────────

def plot_learning_curves(history: dict, save: bool = True) -> None:
    """
    Plot training and validation loss + accuracy over epochs.

    Args:
        history : {
            'train_loss': [...], 'val_loss': [...],
            'train_acc':  [...], 'val_acc':  [...]
        }
        save    : Save figure to disk
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Training History — ResNet-50", fontsize=13, fontweight="bold")

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train", color="#185FA5", lw=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val",   color="#D85A30", lw=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train", color="#185FA5", lw=2)
    axes[1].plot(epochs, history["val_acc"],   label="Val",   color="#D85A30", lw=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_ylim([0.5, 1.0])
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    if save:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        path = PLOTS_DIR / "learning_curves.png"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"  Saved → {path}")

    plt.close()


# ─── Comparison table ─────────────────────────────────────────────────────────

def save_comparison_table(results_dict: dict) -> pd.DataFrame:
    """
    Save a comparison table of all models to CSV.

    Args:
        results_dict : {
            'SVM Baseline': {'accuracy': .., 'precision': .., ...},
            'ResNet-50':    {'accuracy': .., 'precision': .., ...},
        }

    Returns:
        DataFrame — also saved to outputs/results/model_comparison.csv
    """
    rows = []
    for model_name, metrics in results_dict.items():
        rows.append({
            "Model":     model_name,
            "Accuracy":  f"{metrics.get('accuracy', 0):.4f}",
            "Precision": f"{metrics.get('precision', 0):.4f}",
            "Recall":    f"{metrics.get('recall', 0):.4f}",
            "F1 Score":  f"{metrics.get('f1', 0):.4f}",
            "AUC-ROC":   f"{metrics.get('auc_roc', 0):.4f}" if "auc_roc" in metrics else "N/A",
        })

    df = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "model_comparison.csv"
    df.to_csv(path, index=False)
    print(f"\nComparison table saved → {path}")
    print(df.to_string(index=False))
    return df