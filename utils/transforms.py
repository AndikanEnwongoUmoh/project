"""
utils/transforms.py — Medically safe augmentation pipeline for OCT images.

Design decisions:
  - NO vertical flips: retinal anatomy has fixed orientation (optic disc superior).
  - Horizontal flips are safe (left/right eye symmetry).
  - Rotation capped at ±10° to preserve layer geometry.
  - Color jitter is mild to avoid destroying subtle reflectivity cues.
  - CLAHE (Contrast Limited Adaptive Histogram Equalization) optionally applied
    as a pre-processing step to enhance retinal layer contrast.
"""

import random
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageFilter
import torchvision.transforms as T
import torchvision.transforms.functional as TF

import config


# ─────────────────────────────────────────────────────────────────────────────
# CLAHE transform (OpenCV-based, PIL compatible)
# ─────────────────────────────────────────────────────────────────────────────

class CLAHE:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to the
    L channel of LAB color space. Enhances retinal layer contrast while
    limiting noise amplification.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        img_np = np.array(img)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(enhanced)


# ─────────────────────────────────────────────────────────────────────────────
# RandomBrightnessContrast transform (albumentations-style, pure PIL)
# ─────────────────────────────────────────────────────────────────────────────

class RandomBrightnessContrast:
    """Randomly adjust brightness and contrast independently."""

    def __init__(
        self,
        brightness_limit: float = 0.2,
        contrast_limit: float = 0.2,
        p: float = 0.3,
    ):
        self.brightness_limit = brightness_limit
        self.contrast_limit   = contrast_limit
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        from PIL import ImageEnhance
        # Brightness
        b_factor = 1.0 + random.uniform(-self.brightness_limit, self.brightness_limit)
        img = ImageEnhance.Brightness(img).enhance(b_factor)
        # Contrast
        c_factor = 1.0 + random.uniform(-self.contrast_limit, self.contrast_limit)
        img = ImageEnhance.Contrast(img).enhance(c_factor)
        return img


# ─────────────────────────────────────────────────────────────────────────────
# Gaussian Blur (probabilistic)
# ─────────────────────────────────────────────────────────────────────────────

class RandomGaussianBlur:
    """Apply a mild Gaussian blur with probability p."""

    def __init__(self, kernel_size: int = 3, p: float = 0.2):
        self.kernel_size = kernel_size
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return img.filter(ImageFilter.GaussianBlur(radius=self.kernel_size / 6))
        return img


# ─────────────────────────────────────────────────────────────────────────────
# Training transforms
# ─────────────────────────────────────────────────────────────────────────────

def get_train_transforms(image_size: int = 299) -> T.Compose:
    """
    Strong but clinically safe augmentation pipeline.

    Order:
      1. Optional CLAHE (applied to PIL before tensor conversion)
      2. Resize to target size
      3. RandomHorizontalFlip
      4. RandomRotation ±10°
      5. ColorJitter
      6. RandomBrightnessContrast
      7. Optional GaussianBlur
      8. ToTensor
      9. Normalize (ImageNet stats by default)
    """
    aug_cfg = config.AUGMENTATION_CONFIG

    pipeline = []

    if config.AUGMENTATION_CONFIG.get("use_clahe", False):
        pipeline.append(CLAHE(clip_limit=2.0))

    pipeline += [
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(p=aug_cfg["horizontal_flip_prob"]),
        # NO vertical flip — retinal orientation is anatomically fixed
        T.RandomRotation(degrees=aug_cfg["rotation_degrees"], fill=0),
        T.ColorJitter(**aug_cfg["color_jitter"]),
        RandomBrightnessContrast(
            brightness_limit=aug_cfg["color_jitter"]["brightness"],
            contrast_limit=aug_cfg["color_jitter"]["contrast"],
            p=aug_cfg["random_brightness_contrast_prob"],
        ),
        RandomGaussianBlur(
            kernel_size=aug_cfg["gaussian_blur_kernel"],
            p=aug_cfg["gaussian_blur_prob"],
        ),
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ]

    return T.Compose(pipeline)


# ─────────────────────────────────────────────────────────────────────────────
# Validation / Test transforms (no augmentation)
# ─────────────────────────────────────────────────────────────────────────────

def get_val_transforms(image_size: int = 299) -> T.Compose:
    """
    Deterministic pipeline for validation and test sets.
    Only resize + normalize — no stochastic augmentation.
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# TTA transforms (horizontal flip)
# ─────────────────────────────────────────────────────────────────────────────

def get_tta_transforms(image_size: int = 299) -> List[T.Compose]:
    """
    Return a list of deterministic transforms for Test-Time Augmentation.
    Averages predictions over:
      1. Original image
      2. Horizontally flipped image

    Both versions are normalized identically.
    """
    base = [
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ]
    flipped = [
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(p=1.0),   # Always flip
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ]
    return [T.Compose(base), T.Compose(flipped)]


def denormalize(tensor, mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD):
    """
    Reverse ImageNet normalization for visualization.
    Returns a numpy uint8 image (H, W, 3).
    """
    import torch
    t = tensor.clone().cpu()
    for i, (m, s) in enumerate(zip(mean, std)):
        t[i] = t[i] * s + m
    t = t.clamp(0, 1).permute(1, 2, 0).numpy()
    return (t * 255).astype(np.uint8)
