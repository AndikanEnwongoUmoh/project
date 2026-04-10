"""
utils/loss.py — Loss functions with explicit false-positive control.

Provides:
  - FocalLoss: handles class imbalance + hard examples (gamma=2)
  - WeightedCrossEntropy: baseline comparison
  - FPPenaltyLoss: wrapper that adds a false-positive penalty on NORMAL class
  - Temperature Scaling: post-hoc calibration
  - Isotonic Regression calibration: non-parametric alternative
"""

import logging
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import CalibratedClassifierCV

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Focal Loss
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss — Lin et al. 2017.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha:  Per-class weights. Shape (C,) tensor or None (uniform).
        gamma:  Focusing parameter. Higher → more weight on hard examples.
        reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.register_buffer("alpha", alpha)      # may be None → uniform
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, C) raw logits
            targets: (B,)   integer class labels
        """
        B, C = logits.shape
        log_probs = F.log_softmax(logits, dim=1)
        probs     = torch.exp(log_probs)

        # Gather the log-prob and prob for the true class
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)   # (B,)
        pt     = probs.gather(1, targets.unsqueeze(1)).squeeze(1)        # (B,)

        focal_weight = (1.0 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            loss = -alpha_t * focal_weight * log_pt
        else:
            loss = -focal_weight * log_pt

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────────────────────
# Weighted Cross-Entropy (baseline)
# ─────────────────────────────────────────────────────────────────────────────

class WeightedCrossEntropy(nn.Module):
    """Standard cross-entropy with optional per-class weight vector."""

    def __init__(self, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, weight=self.weight)


# ─────────────────────────────────────────────────────────────────────────────
# False-Positive Penalty Loss
# ─────────────────────────────────────────────────────────────────────────────

class FPPenaltyLoss(nn.Module):
    """
    Wraps a base loss and adds an explicit false-positive penalty component.

    Clinical motivation: Predicting a disease when the patient is NORMAL
    causes unnecessary anxiety and clinical follow-up. We penalise this
    error type more heavily than false negatives.

    Penalty term: For each NORMAL sample, compute the mean softmax probability
    assigned to any disease class. This is minimised when the model
    is confident in NORMAL for true NORMAL samples.

    Args:
        base_loss:        FocalLoss or WeightedCrossEntropy instance.
        fp_penalty_weight: Multiplier for the FP penalty component.
        normal_class_idx: Index of NORMAL class in the class list.
    """

    def __init__(
        self,
        base_loss: nn.Module,
        fp_penalty_weight: float = 2.0,
        normal_class_idx: int = 3,
    ):
        super().__init__()
        self.base_loss = base_loss
        self.fp_penalty_weight = fp_penalty_weight
        self.normal_class_idx  = normal_class_idx

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        base = self.base_loss(logits, targets)

        # Isolate NORMAL samples
        normal_mask = targets == self.normal_class_idx
        if normal_mask.sum() == 0:
            return base

        normal_logits = logits[normal_mask]               # (N_normal, C)
        probs = F.softmax(normal_logits, dim=1)           # (N_normal, C)

        # Sum of disease-class probabilities for NORMAL samples (should be ~0)
        disease_classes = [i for i in range(logits.shape[1]) if i != self.normal_class_idx]
        disease_probs   = probs[:, disease_classes].sum(dim=1)   # (N_normal,)
        fp_penalty      = disease_probs.mean()

        return base + self.fp_penalty_weight * fp_penalty


# ─────────────────────────────────────────────────────────────────────────────
# Loss factory
# ─────────────────────────────────────────────────────────────────────────────

def build_loss(
    class_weights_np: Optional[np.ndarray] = None,
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    """
    Build the configured loss function.

    Args:
        class_weights_np: numpy array of per-class weights (from OCTDataset).
        device: target device.

    Returns:
        nn.Module ready for training.
    """
    weight = None
    alpha  = None

    if config.USE_CLASS_WEIGHTED_LOSS and class_weights_np is not None:
        weight = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
        alpha  = weight.clone()

    if config.LOSS_TYPE == "focal":
        if config.FOCAL_ALPHA is not None:
            alpha = torch.tensor(config.FOCAL_ALPHA, dtype=torch.float32, device=device)
        base = FocalLoss(alpha=alpha, gamma=config.FOCAL_GAMMA)
        logger.info(f"Using FocalLoss(gamma={config.FOCAL_GAMMA})")
    else:
        base = WeightedCrossEntropy(weight=weight)
        logger.info("Using WeightedCrossEntropy")

    loss_fn = FPPenaltyLoss(
        base_loss=base,
        fp_penalty_weight=config.FP_PENALTY_WEIGHT,
        normal_class_idx=config.NORMAL_CLASS_IDX,
    )
    logger.info(
        f"FP penalty enabled — weight={config.FP_PENALTY_WEIGHT}, "
        f"normal_class_idx={config.NORMAL_CLASS_IDX}"
    )
    return loss_fn


# ─────────────────────────────────────────────────────────────────────────────
# Temperature Scaling (post-hoc calibration)
# ─────────────────────────────────────────────────────────────────────────────

class TemperatureScaling(nn.Module):
    """
    Guo et al. 2017 — learn a single temperature T on the validation set
    such that softmax(logits / T) is better calibrated.

    Usage:
        ts = TemperatureScaling(model)
        ts.calibrate(val_logits, val_labels)
        calibrated_probs = ts.calibrate_probs(test_logits)
    """

    def __init__(self, model: Optional[nn.Module] = None):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        self.model = model

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def calibrate(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50,
    ) -> float:
        """Optimize temperature using NLL on validation set."""
        nll = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def eval_fn():
            optimizer.zero_grad()
            loss = nll(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(eval_fn)
        T = self.temperature.item()
        logger.info(f"Temperature Scaling — learned T = {T:.4f}")
        return T

    def calibrate_probs(self, logits: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return F.softmax(self.forward(logits), dim=1).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Isotonic Regression calibration
# ─────────────────────────────────────────────────────────────────────────────

class IsotonicCalibrator:
    """
    Per-class isotonic regression calibration using sklearn.
    Fits a monotone regression from raw softmax probs → true probabilities.

    Usage:
        cal = IsotonicCalibrator()
        cal.fit(val_probs, val_labels, num_classes=4)
        calibrated = cal.transform(test_probs)
    """

    def __init__(self):
        self.calibrators: List[IsotonicRegression] = []

    def fit(self, probs: np.ndarray, labels: np.ndarray, num_classes: int = 4):
        """Fit one isotonic regressor per class (one-vs-rest)."""
        self.calibrators = []
        for c in range(num_classes):
            binary_labels = (labels == c).astype(float)
            ir = IsotonicRegression(out_of_bounds="clip")
            ir.fit(probs[:, c], binary_labels)
            self.calibrators.append(ir)
        logger.info("Isotonic calibration fitted.")

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Apply per-class isotonic mapping and renormalise."""
        calibrated = np.stack(
            [self.calibrators[c].predict(probs[:, c]) for c in range(len(self.calibrators))],
            axis=1,
        )
        # Renormalise so probabilities sum to 1
        row_sums = calibrated.sum(axis=1, keepdims=True).clip(min=1e-8)
        return calibrated / row_sums


# ─────────────────────────────────────────────────────────────────────────────
# Per-class threshold tuning
# ─────────────────────────────────────────────────────────────────────────────

def tune_thresholds(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int = 4,
    target_metric: str = "precision",
    min_recall: float = 0.70,
) -> List[float]:
    """
    Grid-search optimal per-class decision thresholds on the validation set.

    Strategy: For each class c, pick the threshold that maximises precision
    while maintaining recall ≥ min_recall (clinically acceptable sensitivity).

    Returns list of per-class thresholds.
    """
    from sklearn.metrics import precision_score, recall_score

    thresholds = []
    grid = np.linspace(0.1, 0.95, 50)

    for c in range(num_classes):
        true_binary = (val_labels == c).astype(int)
        best_thresh = 0.5
        best_prec   = -1.0

        for t in grid:
            pred_binary = (val_probs[:, c] >= t).astype(int)
            if pred_binary.sum() == 0:
                continue
            rec  = recall_score(true_binary, pred_binary, zero_division=0)
            prec = precision_score(true_binary, pred_binary, zero_division=0)
            if rec >= min_recall and prec > best_prec:
                best_prec   = prec
                best_thresh = t

        thresholds.append(float(best_thresh))
        cls_name = config.CLASSES[c]
        logger.info(
            f"  Threshold tuning — {cls_name}: t={best_thresh:.3f}, "
            f"best_precision={best_prec:.3f}"
        )

    return thresholds


def apply_thresholds(probs: np.ndarray, thresholds: List[float]) -> np.ndarray:
    """
    Apply per-class thresholds to probability matrix.
    For each sample: predict the class whose probability exceeds its threshold.
    If multiple classes exceed their threshold, pick the highest probability.
    If none exceed their threshold, fall back to argmax.
    """
    B = probs.shape[0]
    preds = np.zeros(B, dtype=int)
    for i in range(B):
        above = [c for c in range(len(thresholds)) if probs[i, c] >= thresholds[c]]
        if above:
            preds[i] = max(above, key=lambda c: probs[i, c])
        else:
            preds[i] = np.argmax(probs[i])
    return preds
