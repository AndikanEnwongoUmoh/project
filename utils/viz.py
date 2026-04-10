"""
utils/viz.py — Visualisation utilities: Grad-CAM, confusion matrix, ROC/PR curves.

Uses pytorch-grad-cam library for gradient-weighted activation maps.
All outputs are saved to results/explanations/ for clinician review.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image

import config
from utils.transforms import denormalize

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

def get_gradcam_layer(model: nn.Module) -> nn.Module:
    """
    Auto-detect the last convolutional layer for Grad-CAM.
    For EfficientNet from timm, target the last conv block.
    """
    if config.GRADCAM_LAYER is not None:
        # Navigate the attribute path e.g. "features.7.0.conv"
        layer = model
        for attr in config.GRADCAM_LAYER.split("."):
            layer = getattr(layer, attr)
        return layer

    # Auto-detect: find last Conv2d
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No Conv2d found in model for Grad-CAM.")
    return last_conv


def generate_gradcam(
    model: nn.Module,
    img_tensor: torch.Tensor,          # (1, C, H, W) — normalised, on model device
    target_class: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """
    Compute Grad-CAM heatmap using pytorch-grad-cam library.

    Args:
        model:        Trained model.
        img_tensor:   Single image tensor (1, C, H, W).
        target_class: Class index to explain. None → predicted class.
        device:       Model device.

    Returns:
        heatmap: (H, W) float array in [0, 1].
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError:
        logger.error("pytorch-grad-cam not installed. Run: pip install grad-cam")
        return np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE))

    target_layer = [get_gradcam_layer(model)]

    with GradCAM(model=model, target_layers=target_layer) as cam:
        if target_class is not None:
            targets = [ClassifierOutputTarget(target_class)]
        else:
            targets = None
        grayscale_cam = cam(input_tensor=img_tensor.to(device), targets=targets)
        return grayscale_cam[0]   # (H, W)


def overlay_heatmap(
    original_img: np.ndarray,   # (H, W, 3) uint8
    heatmap: np.ndarray,        # (H, W) float [0,1]
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend heatmap onto original image with jet colormap."""
    from matplotlib.cm import jet
    heatmap_colored = (jet(heatmap)[:, :, :3] * 255).astype(np.uint8)
    # Resize heatmap to match image
    if heatmap_colored.shape[:2] != original_img.shape[:2]:
        h, w = original_img.shape[:2]
        heatmap_colored = np.array(
            Image.fromarray(heatmap_colored).resize((w, h), Image.BILINEAR)
        )
    overlay = (alpha * heatmap_colored + (1 - alpha) * original_img).astype(np.uint8)
    return overlay


def save_gradcam_examples(
    model: nn.Module,
    records: List[Tuple],       # list of (img_tensor, label, pred, path)
    output_dir: str,
    tag: str = "correct",
    device: torch.device = torch.device("cpu"),
    num_examples: int = 10,
):
    """
    Generate and save Grad-CAM overlays for a set of examples.

    Args:
        model:       Trained model.
        records:     List of (img_tensor, true_label, pred_label, image_path).
        output_dir:  Directory to save PNG files.
        tag:         "correct" or "false_positive" — used in filenames.
        device:      Model device.
        num_examples: Max number of images to save.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    for i, (img_tensor, true_label, pred_label, img_path) in enumerate(records[:num_examples]):
        if isinstance(img_tensor, torch.Tensor):
            tensor = img_tensor.unsqueeze(0).to(device)
        else:
            tensor = img_tensor

        heatmap     = generate_gradcam(model, tensor, target_class=pred_label, device=device)
        orig_np     = denormalize(img_tensor)           # (H, W, 3) uint8
        overlay     = overlay_heatmap(orig_np, heatmap)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(orig_np);   axes[0].set_title("Original");     axes[0].axis("off")
        axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
        axes[2].imshow(overlay);   axes[2].set_title("Overlay");      axes[2].axis("off")

        true_name = config.CLASSES[true_label]
        pred_name = config.CLASSES[pred_label]
        fig.suptitle(
            f"[{tag.upper()}]  True: {true_name}  |  Pred: {pred_name}",
            fontsize=12, fontweight="bold",
        )

        fname = f"{tag}_true{true_name}_pred{pred_name}_{i:03d}.png"
        fig.savefig(os.path.join(output_dir, fname), bbox_inches="tight", dpi=100)
        plt.close(fig)

    logger.info(f"Saved {min(num_examples, len(records))} Grad-CAM overlays to {output_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: str,
    title: str = "Confusion Matrix",
    normalize: bool = True,
):
    """Save a seaborn heatmap of the confusion matrix."""
    if normalize:
        cm_plot = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        fmt = ".2f"
    else:
        cm_plot = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Confusion matrix saved to {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# ROC and PR Curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curves(roc_data: Dict, output_path: str):
    """Plot per-class ROC curves (one-vs-rest)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]
    for (cls, data), color in zip(roc_data.items(), colors):
        ax.plot(
            data["fpr"], data["tpr"],
            label=f"{cls} (AUC={data['auc']:.3f})",
            color=color, linewidth=2,
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("ROC Curves — One-vs-Rest", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"ROC curves saved to {output_path}")


def plot_pr_curves(pr_data: Dict, output_path: str):
    """Plot per-class Precision-Recall curves."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]
    for (cls, data), color in zip(pr_data.items(), colors):
        ax.plot(
            data["recall"], data["precision"],
            label=f"{cls} (AUC={data['auc']:.3f})",
            color=color, linewidth=2,
        )
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curves", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"PR curves saved to {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Training Curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(log_csv_path: str, output_dir: str):
    """
    Read training CSV log and plot loss + macro F1 vs epoch for each seed.
    """
    import pandas as pd
    if not os.path.exists(log_csv_path):
        logger.warning(f"Training log not found: {log_csv_path}")
        return

    df = pd.read_csv(log_csv_path)
    os.makedirs(output_dir, exist_ok=True)

    for seed, grp in df.groupby("seed"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(grp["epoch"], grp["train_loss"], label="train")
        axes[0].plot(grp["epoch"], grp["val_loss"],   label="val")
        axes[0].set_title(f"Seed {seed} — Loss")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
        axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(grp["epoch"], grp["train_macro_f1"], label="train")
        axes[1].plot(grp["epoch"], grp["val_macro_f1"],   label="val")
        axes[1].set_title(f"Seed {seed} — Macro F1")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Macro F1")
        axes[1].legend(); axes[1].grid(alpha=0.3)

        plt.tight_layout()
        path = os.path.join(output_dir, f"training_curves_seed{seed}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    logger.info(f"Training curves saved to {output_dir}")
