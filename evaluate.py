"""
evaluate.py — Full evaluation pipeline on the official test set.

Steps:
  1. Load ensemble checkpoints (3 seeds).
  2. Collect raw logits / probabilities on the test set.
  3. Apply Test-Time Augmentation (original + horizontal flip).
  4. Ensemble-average probabilities.
  5. Apply per-class thresholds (tuned on val set).
  6. Compute all metrics and write results/report.txt.
  7. Save confusion matrix, ROC/PR curves, training curves.
  8. Identify top misclassified / false positive samples.
  9. Generate Grad-CAM overlays for FP and correct examples.
  10. Apply and compare Temperature Scaling vs Isotonic calibration.
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader


import config
from dataset import build_dataloaders, OCTDataset, collect_image_paths
from model import load_checkpoint, OCTClassifier
from utils.loss import (
    TemperatureScaling,
    IsotonicCalibrator,
    tune_thresholds,
    apply_thresholds,
)
from utils.metrics import compute_metrics, format_metrics_report, find_top_misclassified
from utils.transforms import get_val_transforms, get_tta_transforms
from utils.viz import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_pr_curves,
    save_gradcam_examples,
    plot_training_curves,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def get_probs_single(
    model: OCTClassifier,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
    tta_transforms=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run inference and return (probs, labels) arrays.

    If use_tta=True, averages softmax over all TTA views per image.
    """
    model.eval()
    all_probs  = []
    all_labels = []

    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.numpy()

        if use_tta and tta_transforms:
            # imgs already processed with base transform; we need raw PIL for TTA
            # → handled at Dataset level via path access (see note below)
            # Fallback: just use the batched tensor + its horizontal flip
            logits_views = []
            logits_views.append(model(imgs))                          # original
            logits_views.append(model(torch.flip(imgs, dims=[-1])))   # hflip
            logits_avg = torch.stack(logits_views, dim=0).mean(dim=0)
            probs = F.softmax(logits_avg, dim=1).cpu().numpy()
        else:
            logits = model(imgs)
            probs  = F.softmax(logits, dim=1).cpu().numpy()

        all_probs.append(probs)
        all_labels.append(labels)

    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0)


def ensemble_probs(
    models: List[OCTClassifier],
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Average softmax probabilities across all ensemble models.
    Returns (ensemble_probs, labels).
    """
    all_model_probs = []
    labels_ref = None

    for i, model in enumerate(models):
        logger.info(f"  Running inference — model {i+1}/{len(models)}")
        probs, labels = get_probs_single(model, loader, device, use_tta=use_tta)
        all_model_probs.append(probs)
        labels_ref = labels

    avg_probs = np.stack(all_model_probs, axis=0).mean(axis=0)
    return avg_probs, labels_ref


# ─────────────────────────────────────────────────────────────────────────────
# Load ensemble from config
# ─────────────────────────────────────────────────────────────────────────────

def load_ensemble(device: torch.device) -> Tuple[List[OCTClassifier], List[str]]:
    """Load all ensemble checkpoints listed in the ensemble config JSON."""
    if not os.path.exists(config.ENSEMBLE_CONFIG_PATH):
        raise FileNotFoundError(
            f"Ensemble config not found at {config.ENSEMBLE_CONFIG_PATH}. "
            "Run python train.py first."
        )
    with open(config.ENSEMBLE_CONFIG_PATH) as f:
        ens_cfg = json.load(f)

    models = []
    paths  = []
    for ckpt_path in ens_cfg["checkpoints"]:
        if not os.path.exists(ckpt_path):
            logger.warning(f"Checkpoint not found: {ckpt_path} — skipping.")
            continue
        model = load_checkpoint(ckpt_path, device=device)
        models.append(model)
        paths.append(ckpt_path)

    if not models:
        raise RuntimeError("No valid checkpoints found. Run python train.py first.")

    logger.info(f"Loaded {len(models)} ensemble models.")
    return models, paths


# ─────────────────────────────────────────────────────────────────────────────
# Calibration comparison
# ─────────────────────────────────────────────────────────────────────────────

def run_calibration(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    test_probs: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Fit both Temperature Scaling and Isotonic calibrators on the val set.
    Returns calibrated test probabilities under each method.
    """
    results = {"raw": test_probs}

    # Temperature Scaling
    try:
        ts = TemperatureScaling()
        val_logits = torch.tensor(np.log(val_probs + 1e-8))
        val_labels_t = torch.tensor(val_labels, dtype=torch.long)
        T = ts.calibrate(val_logits, val_labels_t)
        test_logits = torch.tensor(np.log(test_probs + 1e-8))
        results["temperature"] = ts.calibrate_probs(test_logits)
        logger.info(f"Temperature Scaling — T={T:.4f}")
    except Exception as e:
        logger.warning(f"Temperature scaling failed: {e}")

    # Isotonic Regression
    try:
        iso = IsotonicCalibrator()
        iso.fit(val_probs, val_labels, num_classes=config.NUM_CLASSES)
        results["isotonic"] = iso.transform(test_probs)
    except Exception as e:
        logger.warning(f"Isotonic calibration failed: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Error analysis
# ─────────────────────────────────────────────────────────────────────────────

def save_misclassified_images(
    misclassified: List[Dict],
    output_dir: str,
    max_save: int = 50,
):
    """Copy top misclassified images to output_dir for review."""
    os.makedirs(output_dir, exist_ok=True)
    for i, item in enumerate(misclassified[:max_save]):
        src = item["path"]
        ext = Path(src).suffix
        fname = (
            f"{i:03d}_true{item['true_class']}_pred{item['pred_class']}"
            f"_conf{item['confidence']:.3f}{ext}"
        )
        try:
            shutil.copy2(src, os.path.join(output_dir, fname))
        except Exception as e:
            logger.debug(f"Could not copy {src}: {e}")
    logger.info(f"Saved {min(max_save, len(misclassified))} misclassified images to {output_dir}")


def analyze_confusion_pairs(cm: np.ndarray) -> str:
    """Return human-readable summary of the most confused class pairs."""
    lines = ["Most confused class pairs (off-diagonal):"]
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], config.CLASSES[i], config.CLASSES[j]))
    pairs.sort(reverse=True)
    for count, true_cls, pred_cls in pairs[:8]:
        lines.append(f"  True={true_cls:<10} Pred={pred_cls:<10} Count={count}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    os.makedirs(config.RESULTS_DIR,      exist_ok=True)
    os.makedirs(config.EXPLANATIONS_DIR, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds = build_dataloaders()

    # ── Load ensemble ─────────────────────────────────────────────────────────
    models, ckpt_paths = load_ensemble(device)

    # ── Validation probs (for calibration + threshold tuning) ─────────────────
    logger.info("Collecting validation probabilities …")
    val_probs_list  = []
    val_labels_list = []
    for model in models:
        p, l = get_probs_single(model, val_loader, device, use_tta=False)
        val_probs_list.append(p)
        val_labels_list.append(l)
    val_probs  = np.stack(val_probs_list, axis=0).mean(axis=0)
    val_labels = val_labels_list[0]

    # ── Threshold tuning ──────────────────────────────────────────────────────
    logger.info("Tuning per-class thresholds on validation set …")
    tuned_thresholds = tune_thresholds(
        val_probs, val_labels,
        num_classes=config.NUM_CLASSES,
        min_recall=0.70,
    )
    logger.info(f"Tuned thresholds: { {c: f'{t:.3f}' for c, t in zip(config.CLASSES, tuned_thresholds)} }")

    # ── Test probs — without TTA ───────────────────────────────────────────────
    logger.info("Collecting test probabilities (no TTA) …")
    test_probs_no_tta, test_labels = ensemble_probs(models, test_loader, device, use_tta=False)

    # ── Test probs — with TTA ─────────────────────────────────────────────────
    logger.info("Collecting test probabilities (TTA) …")
    test_probs_tta, _ = ensemble_probs(models, test_loader, device, use_tta=True)

    # ── Calibration ───────────────────────────────────────────────────────────
    logger.info("Running calibration …")
    calib_results = run_calibration(val_probs, val_labels, test_probs_tta)

    # ── Collect test image paths (for error analysis) ─────────────────────────
    test_records = [r for r in test_ds.records]
    test_paths   = [r[0] for r in test_records]

    # ── Evaluate all variants ─────────────────────────────────────────────────
    report_lines = ["=" * 70, "RETINAL OCT CLASSIFICATION — FULL EVALUATION REPORT", "=" * 70, ""]
    report_lines.append(f"Ensemble checkpoints: {ckpt_paths}\n")

    def eval_variant(probs, preds, label_tag):
        m = compute_metrics(test_labels, preds, probs, config.CLASSES)
        report_lines.append(format_metrics_report(m, title=label_tag))
        report_lines.append("")
        return m

    # (a) Solo model (last seed), no TTA, default thresholds
    solo_probs, solo_labels = get_probs_single(models[-1], test_loader, device, use_tta=False)
    solo_preds_default = solo_probs.argmax(axis=1)
    eval_variant(solo_probs, solo_preds_default, "[SOLO MODEL — No TTA — Default Thresholds]")

    # (b) Ensemble, no TTA, default thresholds
    preds_no_tta_default = test_probs_no_tta.argmax(axis=1)
    eval_variant(test_probs_no_tta, preds_no_tta_default, "[ENSEMBLE — No TTA — Default Thresholds]")

    # (c) Ensemble, TTA, default thresholds
    preds_tta_default = test_probs_tta.argmax(axis=1)
    m_tta = eval_variant(test_probs_tta, preds_tta_default, "[ENSEMBLE — TTA — Default Thresholds]")

    # (d) Ensemble, TTA, tuned thresholds  ← MAIN RESULT
    preds_tta_tuned = apply_thresholds(test_probs_tta, tuned_thresholds)
    m_main = eval_variant(test_probs_tta, preds_tta_tuned, "[ENSEMBLE — TTA — TUNED THRESHOLDS] ← MAIN RESULT")

    # (e) Temperature scaled
    if "temperature" in calib_results:
        preds_temp = apply_thresholds(calib_results["temperature"], tuned_thresholds)
        eval_variant(calib_results["temperature"], preds_temp, "[ENSEMBLE — TTA — Temperature Scaling — Tuned Thresholds]")

    # (f) Isotonic calibrated
    if "isotonic" in calib_results:
        preds_iso = apply_thresholds(calib_results["isotonic"], tuned_thresholds)
        eval_variant(calib_results["isotonic"], preds_iso, "[ENSEMBLE — TTA — Isotonic Calibration — Tuned Thresholds]")

    # Solo vs Ensemble FPR comparison
    report_lines += ["", "=" * 70, "SOLO vs ENSEMBLE — FPR COMPARISON", "=" * 70]
    solo_m = compute_metrics(solo_labels, solo_preds_default, solo_probs, config.CLASSES)
    ensemble_m = m_main
    report_lines.append(f"\n{'Class':<12} {'Solo FPR':>12} {'Ensemble FPR':>14} {'Δ FPR':>10}")
    report_lines.append("-" * 52)
    for cls in config.CLASSES:
        s_fpr = solo_m["per_class"][cls]["fpr"]
        e_fpr = ensemble_m["per_class"][cls]["fpr"]
        report_lines.append(f"{cls:<12} {s_fpr:>12.4f} {e_fpr:>14.4f} {e_fpr-s_fpr:>10.4f}")

    # Error analysis
    misclassified = find_top_misclassified(
        test_labels, preds_tta_tuned, test_probs_tta, test_paths, top_n=100
    )

    report_lines += ["", "=" * 70, "ERROR ANALYSIS", "=" * 70]
    report_lines.append(f"\nTotal misclassified (tuned ensemble): {len(misclassified)} (showing top 100 by confidence)")
    report_lines.append("\nTop 20 most confidently wrong predictions:")
    for item in misclassified[:20]:
        report_lines.append(
            f"  True={item['true_class']:<10} Pred={item['pred_class']:<10} "
            f"Conf={item['confidence']:.4f}  {item['path']}"
        )

    report_lines += ["", analyze_confusion_pairs(m_main["confusion_matrix"])]

    # Clinical implications
    report_lines += [
        "", "─" * 70,
        "CLINICAL IMPLICATIONS OF ERROR TYPES:",
        "",
        "  CNV → NORMAL (False Negative CNV):",
        "    Missed neovascularization may lead to untreated progressive vision loss.",
        "",
        "  DME → NORMAL (False Negative DME):",
        "    Missed macular edema may delay treatment and worsen prognosis.",
        "",
        "  NORMAL → CNV/DME/DRUSEN (False Positive — highest clinical priority):",
        "    Unnecessary patient anxiety, costly follow-up imaging, and potential",
        "    overtreatment. The FP penalty loss and tuned thresholds target this directly.",
        "",
        "  DRUSEN → CNV / DME (False Positive disease upcoding):",
        "    Drusen are benign in isolation; classifying them as active disease",
        "    leads to inappropriate anti-VEGF treatment recommendation.",
        "─" * 70,
    ]

    report_lines += ["", "Tuned thresholds used:"]
    for cls, t in zip(config.CLASSES, tuned_thresholds):
        report_lines.append(f"  {cls:<10}: {t:.4f}")

    # Write report
    report_text = "\n".join(report_lines)
    with open(config.REPORT_PATH, "w") as f:
        f.write(report_text)
    logger.info(f"Report written to {config.REPORT_PATH}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_confusion_matrix(
        m_main["confusion_matrix"], config.CLASSES,
        os.path.join(config.RESULTS_DIR, "confusion_matrix.png"),
        title="Confusion Matrix — Ensemble + TTA + Tuned Thresholds",
    )
    plot_roc_curves(
        m_main["roc_curves"],
        os.path.join(config.RESULTS_DIR, "roc_curves.png"),
    )
    plot_pr_curves(
        m_main["pr_curves"],
        os.path.join(config.RESULTS_DIR, "pr_curves.png"),
    )
    plot_training_curves(config.LOG_CSV_PATH, config.RESULTS_DIR)

    # ── Save misclassified images ──────────────────────────────────────────────
    misclassified_dir = os.path.join(config.RESULTS_DIR, "misclassified")
    save_misclassified_images(misclassified, misclassified_dir)

    # False positives on NORMAL specifically
    fp_normal = [
        x for x in misclassified
        if x["true_class"] == "NORMAL" and x["pred_class"] != "NORMAL"
    ]
    fp_dir = os.path.join(config.RESULTS_DIR, "false_positives_normal")
    save_misclassified_images(fp_normal, fp_dir, max_save=50)

    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    logger.info("Generating Grad-CAM explanations …")
    main_model = models[0]

    # Build lookup: path → (tensor, label, pred) for FP examples
    val_tf = get_val_transforms(config.IMAGE_SIZE)

    def load_tensor(path):
        img = Image.open(path).convert("RGB")
        return val_tf(img)

    fp_records = []
    for item in fp_normal[:config.NUM_GRADCAM_EXAMPLES]:
        try:
            t = load_tensor(item["path"])
            l = config.CLASSES.index(item["true_class"])
            p = config.CLASSES.index(item["pred_class"])
            fp_records.append((t, l, p, item["path"]))
        except Exception:
            pass

    # Correct NORMAL predictions
    correct_normal = []
    for path, cls, _ in test_records:
        if cls != "NORMAL":
            continue
        idx = test_paths.index(path)
        if preds_tta_tuned[idx] == config.CLASSES.index("NORMAL"):
            correct_normal.append(path)
        if len(correct_normal) >= config.NUM_GRADCAM_EXAMPLES:
            break

    correct_records = []
    for path in correct_normal[:config.NUM_GRADCAM_EXAMPLES]:
        try:
            t = load_tensor(path)
            l = config.CLASSES.index("NORMAL")
            correct_records.append((t, l, l, path))
        except Exception:
            pass

    save_gradcam_examples(
        main_model, fp_records,
        output_dir=os.path.join(config.EXPLANATIONS_DIR, "false_positives"),
        tag="false_positive",
        device=device,
    )
    save_gradcam_examples(
        main_model, correct_records,
        output_dir=os.path.join(config.EXPLANATIONS_DIR, "correct"),
        tag="correct",
        device=device,
    )

    logger.info("\n✓ Evaluation complete.")
    logger.info(f"  Report      : {config.REPORT_PATH}")
    logger.info(f"  Figures     : {config.RESULTS_DIR}/")
    logger.info(f"  Grad-CAM    : {config.EXPLANATIONS_DIR}/")
    logger.info(f"  Accuracy    : {m_main['accuracy']:.4f}")
    logger.info(f"  Macro F1    : {m_main['macro_f1']:.4f}")
    logger.info(f"  Macro Prec  : {m_main['macro_precision']:.4f}")
    logger.info(f"  ROC-AUC     : {m_main.get('roc_auc_macro', 'N/A')}")


if __name__ == "__main__":
    main()