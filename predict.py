"""
predict.py — Batch and single-image inference with ensemble + TTA.

Usage:
    # Single image
    python predict.py --input path/to/image.jpg

    # Folder (batch)
    python predict.py --input path/to/folder/ --output results/predictions.csv

    # With Grad-CAM overlay
    python predict.py --input image.jpg --gradcam

Each prediction returns:
  - predicted_class: CNV | DME | DRUSEN | NORMAL
  - confidence:      max softmax probability after averaging TTA + ensemble
  - low_confidence:  True if confidence < 0.70
  - class_probs:     dict of per-class probabilities
  - gradcam_path:    path to saved overlay (if --gradcam)
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import argparse
import csv
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


import config
from model import load_checkpoint, OCTClassifier
from utils.loss import apply_thresholds
from utils.transforms import get_val_transforms, get_tta_transforms
from utils.viz import generate_gradcam, overlay_heatmap, save_gradcam_examples
from utils.transforms import denormalize

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Load ensemble
# ─────────────────────────────────────────────────────────────────────────────

def load_ensemble_for_inference(device: torch.device) -> Tuple[List[OCTClassifier], List[float]]:
    """
    Load ensemble checkpoints and tuned thresholds from ensemble config JSON.
    Returns (models, thresholds).
    """
    if not os.path.exists(config.ENSEMBLE_CONFIG_PATH):
        raise FileNotFoundError(
            f"Ensemble config not found: {config.ENSEMBLE_CONFIG_PATH}. "
            "Run python train.py then python evaluate.py first."
        )

    with open(config.ENSEMBLE_CONFIG_PATH) as f:
        ens_cfg = json.load(f)

    models = []
    for ckpt_path in ens_cfg["checkpoints"]:
        if os.path.exists(ckpt_path):
            models.append(load_checkpoint(ckpt_path, device=device))
        else:
            logger.warning(f"Checkpoint not found: {ckpt_path}")

    if not models:
        raise RuntimeError("No ensemble checkpoints loaded.")

    # Load tuned thresholds (saved separately by evaluate.py)
    thresholds_path = os.path.join(config.RESULTS_DIR, "tuned_thresholds.json")
    if os.path.exists(thresholds_path):
        with open(thresholds_path) as f:
            thresholds_dict = json.load(f)
        thresholds = [thresholds_dict.get(c, 0.5) for c in config.CLASSES]
    else:
        logger.warning("Tuned thresholds not found — using defaults (0.5 per class).")
        thresholds = [0.5] * config.NUM_CLASSES

    logger.info(f"Loaded {len(models)} ensemble models.")
    return models, thresholds


# ─────────────────────────────────────────────────────────────────────────────
# Per-image inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_image(
    img: Image.Image,
    models: List[OCTClassifier],
    thresholds: List[float],
    device: torch.device,
    use_tta: bool = True,
) -> Dict:
    """
    Run ensemble + TTA inference on a single PIL image.

    Returns:
        {
            "predicted_class": str,
            "confidence": float,
            "low_confidence": bool,
            "class_probs": {cls: prob},
            "ensemble_agreement": float,   # fraction of models agreeing with final pred
        }
    """
    val_tf  = get_val_transforms(config.IMAGE_SIZE)
    all_probs = []

    for model in models:
        model.eval()
        # Standard view
        tensor = val_tf(img).unsqueeze(0).to(device)
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).cpu().numpy()[0]

        if use_tta:
            # Horizontal flip
            flipped = torch.flip(tensor, dims=[-1])
            logits_f = model(flipped)
            probs_f  = F.softmax(logits_f, dim=1).cpu().numpy()[0]
            probs    = (probs + probs_f) / 2.0

        all_probs.append(probs)

    # Ensemble average
    avg_probs = np.stack(all_probs, axis=0).mean(axis=0)

    # Apply per-class thresholds
    pred_idx = apply_thresholds(avg_probs[np.newaxis, :], thresholds)[0]
    pred_cls = config.CLASSES[pred_idx]
    confidence = float(avg_probs[pred_idx])

    # Ensemble agreement: fraction of models predicting same class
    per_model_preds = [np.argmax(p) for p in all_probs]
    agreement = float(sum(1 for p in per_model_preds if p == pred_idx) / len(all_probs))

    return {
        "predicted_class":    pred_cls,
        "confidence":         round(confidence, 6),
        "low_confidence":     confidence < config.LOW_CONFIDENCE_THRESHOLD,
        "class_probs":        {c: round(float(avg_probs[i]), 6) for i, c in enumerate(config.CLASSES)},
        "ensemble_agreement": round(agreement, 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM for a single image
# ─────────────────────────────────────────────────────────────────────────────

def predict_with_gradcam(
    img: Image.Image,
    model: OCTClassifier,
    result: Dict,
    output_path: str,
    device: torch.device,
) -> str:
    """
    Generate and save Grad-CAM overlay for the predicted class.
    Returns path to saved image.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utils.transforms import get_val_transforms, denormalize

    val_tf = get_val_transforms(config.IMAGE_SIZE)
    tensor = val_tf(img).unsqueeze(0)
    pred_idx = config.CLASSES.index(result["predicted_class"])

    heatmap  = generate_gradcam(model, tensor, target_class=pred_idx, device=device)
    orig_np  = denormalize(tensor[0])
    overlay  = overlay_heatmap(orig_np, heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(orig_np);   axes[0].set_title("Original");  axes[0].axis("off")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    axes[2].imshow(overlay);   axes[2].set_title("Overlay");   axes[2].axis("off")
    fig.suptitle(
        f"Prediction: {result['predicted_class']}  |  Confidence: {result['confidence']:.4f}",
        fontsize=12, fontweight="bold",
    )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=100)
    plt.close(fig)
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Retinal OCT Inference")
    parser.add_argument("--input",   required=True,  help="Image path or folder")
    parser.add_argument("--output",  default=None,   help="CSV output path for batch mode")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM overlays")
    parser.add_argument("--no-tta",  action="store_true", help="Disable TTA")
    parser.add_argument("--device",  default=None,   help="cuda | cpu (auto-detect if not set)")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_tta = not args.no_tta

    models, thresholds = load_ensemble_for_inference(device)
    logger.info(f"Thresholds: { {c: t for c, t in zip(config.CLASSES, thresholds)} }")

    # Collect input paths
    input_path = Path(args.input)
    if input_path.is_file():
        image_paths = [input_path]
    elif input_path.is_dir():
        image_paths = [
            p for p in input_path.rglob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        logger.info(f"Found {len(image_paths)} images in {input_path}")
    else:
        raise FileNotFoundError(f"Input not found: {args.input}")

    results_list = []
    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Could not open {img_path}: {e}")
            continue

        result = predict_image(img, models, thresholds, device, use_tta=use_tta)
        result["image_path"] = str(img_path)

        # Grad-CAM
        if args.gradcam:
            gcam_path = str(img_path).replace(input_path.suffix, "_gradcam.png") if input_path.is_file() \
                        else os.path.join(config.EXPLANATIONS_DIR, "inference", img_path.name.replace(img_path.suffix, "_gradcam.png"))
            predict_with_gradcam(img, models[0], result, gcam_path, device)
            result["gradcam_path"] = gcam_path

        results_list.append(result)

        flag = " ⚠ LOW CONFIDENCE" if result["low_confidence"] else ""
        logger.info(
            f"{img_path.name}: {result['predicted_class']} "
            f"(conf={result['confidence']:.4f}, agreement={result['ensemble_agreement']:.2f}){flag}"
        )

    # Output
    if args.output and results_list:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        flat_rows = []
        for r in results_list:
            row = {"image_path": r["image_path"],
                   "predicted_class": r["predicted_class"],
                   "confidence": r["confidence"],
                   "low_confidence": r["low_confidence"],
                   "ensemble_agreement": r["ensemble_agreement"]}
            for c in config.CLASSES:
                row[f"prob_{c}"] = r["class_probs"][c]
            if "gradcam_path" in r:
                row["gradcam_path"] = r["gradcam_path"]
            flat_rows.append(row)

        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=flat_rows[0].keys())
            writer.writeheader()
            writer.writerows(flat_rows)
        logger.info(f"Results saved to {args.output}")

    elif not args.output and len(results_list) == 1:
        import pprint
        print("\nPrediction Result:")
        pprint.pprint(results_list[0])

    return results_list


if __name__ == "__main__":
    main()