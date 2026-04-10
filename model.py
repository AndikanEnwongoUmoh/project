"""
model.py — EfficientNet-based model with two-stage fine-tuning schedule.

Architecture:
  - EfficientNet-B3/B4/B5 backbone pretrained on ImageNet (via timm).
  - Custom 4-class classification head with Dropout.
  - Two-stage training:
      Stage 1: Freeze backbone → train head only (fast convergence).
      Stage 2: Unfreeze last N blocks → fine-tune end-to-end.
  - Parameter logging at each stage.
  - ONNX export utility.
"""

import logging
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import timm

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Model definition
# ─────────────────────────────────────────────────────────────────────────────

class OCTClassifier(nn.Module):
    """
    EfficientNet backbone with a custom classification head.

    Args:
        model_name: timm model identifier (e.g. 'efficientnet_b3').
        num_classes: Number of output classes.
        pretrained:  Load ImageNet pretrained weights.
        dropout:     Dropout rate before the final linear layer.
    """

    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        num_classes: int = config.NUM_CLASSES,
        pretrained: bool = config.PRETRAINED,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        # Load backbone (without the default classifier head)
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,       # Remove default head → outputs feature vector
            global_pool="avg",
        )

        # Feature dimension varies by model variant
        feature_dim = self.backbone.num_features
        logger.info(f"Backbone {model_name}: feature_dim={feature_dim}")

        # Custom classification head
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)    # (B, feature_dim)
        logits   = self.head(features) # (B, num_classes)
        return logits


# ─────────────────────────────────────────────────────────────────────────────
# Parameter management utilities
# ─────────────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def log_parameter_counts(model: nn.Module, stage: str):
    total, trainable = count_parameters(model)
    logger.info(
        f"[{stage}] Parameters — total: {total:,}  |  trainable: {trainable:,}  "
        f"({100.0 * trainable / max(total, 1):.1f}%)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Two-stage fine-tuning
# ─────────────────────────────────────────────────────────────────────────────

def freeze_backbone(model: OCTClassifier):
    """Stage 1: Freeze all backbone parameters; head remains trainable."""
    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True
    log_parameter_counts(model, "Stage 1 — backbone frozen")


def unfreeze_last_blocks(model: OCTClassifier, n_blocks: int = config.UNFREEZE_BLOCKS):
    """
    Stage 2: Unfreeze the last n_blocks of the EfficientNet backbone.

    EfficientNet (timm) exposes `backbone.blocks` — a ModuleList of MBConv stages.
    We unfreeze blocks[-n_blocks:] and the head BN/classifier layers.
    """
    # First ensure all backbone params are frozen
    for param in model.backbone.parameters():
        param.requires_grad = False

    # Unfreeze final n blocks
    blocks = None
    if hasattr(model.backbone, "blocks"):
        blocks = model.backbone.blocks
    elif hasattr(model.backbone, "features"):
        blocks = model.backbone.features

    if blocks is not None:
        n = len(blocks)
        for i, block in enumerate(blocks):
            if i >= n - n_blocks:
                for param in block.parameters():
                    param.requires_grad = True
    else:
        logger.warning(
            "Could not identify backbone block structure. "
            "Unfreezing final 30% of backbone parameters instead."
        )
        params = list(model.backbone.parameters())
        cutoff = int(len(params) * 0.7)
        for param in params[cutoff:]:
            param.requires_grad = True

    # Always unfreeze head normalization layers
    if hasattr(model.backbone, "conv_head"):
        for param in model.backbone.conv_head.parameters():
            param.requires_grad = True
    if hasattr(model.backbone, "bn2"):
        for param in model.backbone.bn2.parameters():
            param.requires_grad = True

    # Head is always trainable
    for param in model.head.parameters():
        param.requires_grad = True

    log_parameter_counts(model, f"Stage 2 — last {n_blocks} blocks unfrozen")


def build_optimizer_stage1(model: OCTClassifier) -> torch.optim.Optimizer:
    """AdamW on head parameters only (Stage 1)."""
    params = [p for p in model.head.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=config.HEAD_LR, weight_decay=config.WEIGHT_DECAY)


def build_optimizer_stage2(model: OCTClassifier) -> torch.optim.Optimizer:
    """
    AdamW with different LRs for backbone (unfrozen layers) and head (Stage 2).
    """
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params     = [p for p in model.head.parameters()     if p.requires_grad]

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": config.BACKBONE_LR},
            {"params": head_params,     "lr": config.HEAD_LR},
        ],
        weight_decay=config.WEIGHT_DECAY,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Scheduler with warm-up
# ─────────────────────────────────────────────────────────────────────────────

def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = config.WARMUP_EPOCHS,
):
    """
    Linear warmup → CosineAnnealing schedule.
    Uses SequentialLR (PyTorch ≥1.13).
    """
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(total_epochs - warmup_epochs, 1))

    return SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(
    model: OCTClassifier,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    seed: int,
    path: Optional[str] = None,
):
    path = path or config.ENSEMBLE_CHECKPOINT_TEMPLATE.format(seed=seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch":      epoch,
            "seed":       seed,
            "model_name": model.model_name,
            "state_dict": model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "metrics":    metrics,
        },
        path,
    )
    logger.info(f"Checkpoint saved → {path}  (epoch={epoch}, metrics={metrics})")


def load_checkpoint(
    path: str,
    device: torch.device = torch.device("cpu"),
) -> OCTClassifier:
    """Load a checkpoint and return a ready-to-evaluate model."""
    ckpt = torch.load(path, map_location=device)
    model = OCTClassifier(model_name=ckpt.get("model_name", config.MODEL_NAME))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    logger.info(f"Loaded checkpoint from {path}  (epoch={ckpt.get('epoch', '?')})")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# ONNX export
# ─────────────────────────────────────────────────────────────────────────────

def export_onnx(
    model: OCTClassifier,
    output_path: str = config.ONNX_EXPORT_PATH,
    image_size: int = config.IMAGE_SIZE,
    device: torch.device = torch.device("cpu"),
):
    """Export model to ONNX for portable inference."""
    model.eval().to(device)
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )
    logger.info(f"ONNX model exported to {output_path}")
