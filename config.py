"""
config.py — Central configuration for the Retinal OCT Classification Pipeline.
All hyperparameters, paths, and reproducibility seeds are defined here.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict

# ─────────────────────────────────────────────
# Reproducibility Seeds (3 ensemble runs)
# ─────────────────────────────────────────────
ENSEMBLE_SEEDS: List[int] = [42, 123, 2024]

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
DATA_ROOT: str = os.environ.get("DATA_ROOT", "./data")  # Set DATA_ROOT env var to your dataset path
TRAIN_DIR: str = os.path.join(DATA_ROOT, "train")
VAL_DIR: str = os.path.join(DATA_ROOT, "val")
TEST_DIR: str = os.path.join(DATA_ROOT, "test")
RESULTS_DIR: str = "./results"
CHECKPOINTS_DIR: str = "./checkpoints"
EXPLANATIONS_DIR: str = "./results/explanations"
DATA_AUDIT_PATH: str = "./results/data_audit.txt"
REPORT_PATH: str = "./results/report.txt"
LOG_CSV_PATH: str = "./results/training_log.csv"

# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
CLASSES: List[str] = ["CNV", "DME", "DRUSEN", "NORMAL"]
NUM_CLASSES: int = 4
IMAGE_SIZE: int = 299          # 299×299 (EfficientNet-B3 native). Change to 384 to test B4/B5.
NUM_WORKERS: int = 4
PIN_MEMORY: bool = True

# ImageNet normalization (default; override with dataset-specific stats after computing them)
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
MODEL_NAME: str = "efficientnet_b3"   # timm model name; alternatives: efficientnet_b4, efficientnet_b5
PRETRAINED: bool = True
DROPOUT: float = 0.4
FREEZE_BACKBONE_EPOCHS: int = 5       # Stage 1: head-only training
UNFREEZE_BLOCKS: int = 4             # Number of last blocks to unfreeze in Stage 2

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
BATCH_SIZE: int = 32
MAX_EPOCHS: int = 50
HEAD_LR: float = 1e-4
BACKBONE_LR: float = 1e-5
WEIGHT_DECAY: float = 1e-2
WARMUP_EPOCHS: int = 3
EARLY_STOPPING_PATIENCE: int = 8
EARLY_STOPPING_METRIC: str = "val_macro_f1"   # or "val_macro_precision"
GRAD_CLIP_MAX_NORM: float = 1.0
USE_AMP: bool = True              # Mixed precision

# ─────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────
LOSS_TYPE: str = "focal"          # "focal" or "weighted_ce"
FOCAL_GAMMA: float = 2.0
FOCAL_ALPHA: Optional[List[float]] = None   # None → computed from class frequencies
FP_PENALTY_WEIGHT: float = 2.0    # Extra penalty for false positives on NORMAL class
NORMAL_CLASS_IDX: int = 3         # Index of NORMAL in CLASSES list

# ─────────────────────────────────────────────
# Class Imbalance
# ─────────────────────────────────────────────
USE_WEIGHTED_SAMPLER: bool = True  # WeightedRandomSampler in DataLoader
USE_CLASS_WEIGHTED_LOSS: bool = True

# ─────────────────────────────────────────────
# Augmentation
# ─────────────────────────────────────────────
AUGMENTATION_CONFIG: Dict = {
    "horizontal_flip_prob": 0.5,
    "rotation_degrees": 10,
    "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.1, "hue": 0.05},
    "gaussian_blur_prob": 0.2,
    "gaussian_blur_kernel": 3,
    "use_clahe": False,           # Set True to enable CLAHE preprocessing
    "random_brightness_contrast_prob": 0.3,
}

# ─────────────────────────────────────────────
# Evaluation & Inference
# ─────────────────────────────────────────────
USE_TTA: bool = True              # Test-Time Augmentation at inference
TTA_STEPS: int = 2                # Number of TTA augmentations (orig + flipped)
LOW_CONFIDENCE_THRESHOLD: float = 0.70  # Flag predictions below this confidence
CALIBRATION_METHOD: str = "both"  # "temperature_scaling", "isotonic", or "both"

# Per-class decision thresholds (defaults 0.5; tuned on val set during training)
# Initialized here; overwritten by threshold tuning in evaluate.py
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "CNV": 0.5,
    "DME": 0.5,
    "DRUSEN": 0.5,
    "NORMAL": 0.5,
}

# ─────────────────────────────────────────────
# Ensemble
# ─────────────────────────────────────────────
ENSEMBLE_CHECKPOINT_TEMPLATE: str = "./checkpoints/best_model_seed{seed}.pth"
ENSEMBLE_CONFIG_PATH: str = "./checkpoints/ensemble_config.json"

# ─────────────────────────────────────────────
# Explainability
# ─────────────────────────────────────────────
GRADCAM_LAYER: Optional[str] = None  # None → auto-detect last conv layer
NUM_GRADCAM_EXAMPLES: int = 10       # Examples saved per class

# ─────────────────────────────────────────────
# Deployment
# ─────────────────────────────────────────────
API_HOST: str = "0.0.0.0"
API_PORT: int = 8000
ONNX_EXPORT_PATH: str = "./checkpoints/model_ensemble.onnx"

# ─────────────────────────────────────────────
# Hashing / Deduplication
# ─────────────────────────────────────────────
HASH_METHOD: str = "md5"          # "md5" or "perceptual"
PERCEPTUAL_HASH_SIZE: int = 16    # Hash size for perceptual hashing
