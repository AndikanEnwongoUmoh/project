"""
utils/metrics.py — Comprehensive classification metrics for OCT evaluation.

Computes per-class and macro:
  Accuracy, Precision, Recall (Sensitivity), F1, Specificity, FPR,
  ROC-AUC (OvR), PR-AUC, Confusion Matrix.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    auc,
    f1_score,
    precision_score,
    recall_score,
)

import config

logger = logging.getLogger(__name__)


def compute_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    class_names: List[str] = config.CLASSES,
) -> Dict:
    """
    Full metric suite.

    Args:
        labels:      (N,) true integer labels
        preds:       (N,) predicted integer labels
        probs:       (N, C) softmax probability matrix
        class_names: ordered list of class names

    Returns:
        Dictionary with all metrics.
    """
    n_classes = len(class_names)
    metrics = {}

    # Overall accuracy
    metrics["accuracy"] = float(accuracy_score(labels, preds))

    # Per-class and macro from sklearn
    metrics["macro_f1"]        = float(f1_score(labels, preds, average="macro", zero_division=0))
    metrics["macro_precision"] = float(precision_score(labels, preds, average="macro", zero_division=0))
    metrics["macro_recall"]    = float(recall_score(labels, preds, average="macro", zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(labels, preds, labels=list(range(n_classes)))
    metrics["confusion_matrix"] = cm

    # Per-class metrics
    per_class = {}
    for i, cls in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn

        precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall      = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr         = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        f1          = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[cls] = {
            "precision":   float(precision),
            "recall":      float(recall),      # sensitivity
            "specificity": float(specificity),
            "fpr":         float(fpr),         # false positive rate
            "f1":          float(f1),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        }

    metrics["per_class"] = per_class

    # ROC-AUC (one-vs-rest, macro)
    try:
        metrics["roc_auc_macro"] = float(
            roc_auc_score(labels, probs, multi_class="ovr", average="macro")
        )
    except Exception as e:
        logger.warning(f"ROC-AUC computation failed: {e}")
        metrics["roc_auc_macro"] = None

    # Per-class ROC and PR curves (for plotting)
    roc_data = {}
    pr_data  = {}
    for i, cls in enumerate(class_names):
        binary = (labels == i).astype(int)
        fpr_arr, tpr_arr, _ = roc_curve(binary, probs[:, i])
        pr_p, pr_r, _       = precision_recall_curve(binary, probs[:, i])
        roc_data[cls] = {"fpr": fpr_arr.tolist(), "tpr": tpr_arr.tolist(),
                         "auc": float(auc(fpr_arr, tpr_arr))}
        pr_data[cls]  = {"precision": pr_p.tolist(), "recall": pr_r.tolist(),
                         "auc": float(auc(pr_r, pr_p))}   # note: recall on x-axis

    metrics["roc_curves"] = roc_data
    metrics["pr_curves"]  = pr_data

    return metrics


def format_metrics_report(metrics: Dict, title: str = "Evaluation Report") -> str:
    """Render a human-readable text report from metrics dict."""
    lines = [
        "=" * 70,
        title,
        "=" * 70,
        f"Overall Accuracy:      {metrics['accuracy']:.4f}",
        f"Macro F1:              {metrics['macro_f1']:.4f}",
        f"Macro Precision:       {metrics['macro_precision']:.4f}",
        f"Macro Recall:          {metrics['macro_recall']:.4f}",
    ]
    if metrics.get("roc_auc_macro") is not None:
        lines.append(f"Macro ROC-AUC (OvR):   {metrics['roc_auc_macro']:.4f}")

    lines += ["", f"{'Class':<12} {'Prec':>7} {'Rec':>7} {'Spec':>7} "
                   f"{'FPR':>7} {'F1':>7} {'TP':>6} {'FP':>6} {'FN':>6} {'TN':>6}"]
    lines.append("-" * 75)

    for cls, m in metrics["per_class"].items():
        lines.append(
            f"{cls:<12} {m['precision']:>7.4f} {m['recall']:>7.4f} "
            f"{m['specificity']:>7.4f} {m['fpr']:>7.4f} {m['f1']:>7.4f} "
            f"{m['tp']:>6} {m['fp']:>6} {m['fn']:>6} {m['tn']:>6}"
        )

    # Per-class ROC-AUC
    lines += ["", "Per-class ROC-AUC:"]
    for cls, roc in metrics["roc_curves"].items():
        lines.append(f"  {cls:<12} AUC = {roc['auc']:.4f}")

    lines += ["", "Per-class PR-AUC:"]
    for cls, pr in metrics["pr_curves"].items():
        lines.append(f"  {cls:<12} AUC = {pr['auc']:.4f}")

    lines.append("=" * 70)
    return "\n".join(lines)


def find_top_misclassified(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    paths: List[str],
    top_n: int = 20,
) -> List[Dict]:
    """
    Find the most confidently wrong predictions (false positives included).

    Returns list of dicts with path, true_class, pred_class, confidence.
    Sorted by confidence in wrong prediction (descending).
    """
    wrong_mask = labels != preds
    wrong_indices = np.where(wrong_mask)[0]

    results = []
    for idx in wrong_indices:
        conf = float(probs[idx, preds[idx]])
        results.append({
            "path":       paths[idx],
            "true_class": config.CLASSES[labels[idx]],
            "pred_class": config.CLASSES[preds[idx]],
            "confidence": conf,
        })

    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results[:top_n]


def compute_epoch_metrics(
    labels: List[int],
    preds: List[int],
    loss: float,
) -> Dict:
    """Lightweight per-epoch metrics for training loop logging."""
    labels_np = np.array(labels)
    preds_np  = np.array(preds)
    n_cls = config.NUM_CLASSES

    cm = confusion_matrix(labels_np, preds_np, labels=list(range(n_cls)))
    per_class_f1 = []
    for i in range(n_cls):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class_f1.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)

    return {
        "loss":         loss,
        "accuracy":     float(accuracy_score(labels_np, preds_np)),
        "macro_f1":     float(np.mean(per_class_f1)),
        "per_class_f1": {config.CLASSES[i]: per_class_f1[i] for i in range(n_cls)},
    }
