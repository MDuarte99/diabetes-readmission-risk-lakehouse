"""Model evaluation metrics: PR-AUC, ROC-AUC, recall, Brier, calibration."""

import numpy as np
from sklearn.metrics import (
    auc, precision_recall_curve, roc_auc_score, roc_curve,
    recall_score, brier_score_loss, calibration_curve
)
import matplotlib.pyplot as plt


def compute_metrics(y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict:
    """
    Compute comprehensive metrics: PR-AUC, ROC-AUC, recall, Brier, calibration.

    Args:
        y_true: ground truth labels (0/1)
        y_pred_proba: predicted probabilities [0, 1]

    Returns:
        dict with metrics
    """
    y_pred = (y_pred_proba >= 0.5).astype(int)

    # PR-AUC
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = auc(recall, precision)

    # ROC-AUC
    roc_auc = roc_auc_score(y_true, y_pred_proba)

    # Recall at 50% threshold
    recall_at_50 = recall_score(y_true, y_pred)

    # Recall at 30% threshold (lower alert budget—catch more positives)
    recall_at_30 = recall_score(y_true, (y_pred_proba >= 0.30).astype(int))

    # Brier score (calibration)
    brier = brier_score_loss(y_true, y_pred_proba)

    # Calibration: expected vs observed frequency
    prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10)
    calibration_error = np.mean(np.abs(prob_true - prob_pred))

    # Baseline: always predict mean
    baseline_brier = brier_score_loss(y_true, np.full_like(y_pred_proba, y_true.mean()))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "recall_at_50": recall_at_50,
        "recall_at_30": recall_at_30,
        "brier_score": brier,
        "baseline_brier": baseline_brier,
        "calibration_error": calibration_error,
    }


def plot_calibration_curve(y_true: np.ndarray, y_pred_proba: np.ndarray, model_name: str = ""):
    """Plot calibration curve: predicted vs observed frequency."""
    prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10, strategy="uniform")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax.plot(prob_pred, prob_true, "s-", linewidth=2, label=f"{model_name} model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curve")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_roc_curve(y_true: np.ndarray, y_pred_proba: np.ndarray, model_name: str = ""):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random classifier")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_pr_curve(y_true: np.ndarray, y_pred_proba: np.ndarray, model_name: str = ""):
    """Plot precision-recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = auc(recall, precision)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, linewidth=2, label=f"{model_name} (PR-AUC={pr_auc:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig
