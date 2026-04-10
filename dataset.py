"""
dataset.py — Data pipeline for Retinal OCT Classification.

Responsibilities:
  - Image hashing & deduplication across train/val/test splits
  - Patient-aware GroupKFold splits from filenames
  - PyTorch Dataset + DataLoader construction
  - WeightedRandomSampler for class imbalance
  - Full audit trail written to results/data_audit.txt
"""

import os
import re
import csv
import hashlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imagehash
import numpy as np
from PIL import Image
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
from torchvision import transforms as T

import config
from utils.transforms import get_train_transforms, get_val_transforms

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Hashing utilities
# ─────────────────────────────────────────────────────────────────────────────

def md5_hash(path: str) -> str:
    """Compute MD5 hash of a file's raw bytes."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_hash(path: str, hash_size: int = 16) -> str:
    """Compute perceptual hash (pHash) of an image — robust to minor re-encodings."""
    img = Image.open(path).convert("RGB")
    return str(imagehash.phash(img, hash_size=hash_size))


def compute_hash(path: str) -> str:
    if config.HASH_METHOD == "md5":
        return md5_hash(path)
    return perceptual_hash(path, config.PERCEPTUAL_HASH_SIZE)


# ─────────────────────────────────────────────────────────────────────────────
# Patient ID extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_patient_id(filename: str) -> str:
    """
    Extract patient ID from Kermany2018 filenames.

    Expected pattern examples:
      CNV-123456-1.jpeg  → patient_id = "123456"
      DME-789-5.jpeg     → patient_id = "789"
      NORMAL-1234-001.jpeg

    Falls back to the full filename stem if no numeric ID is found.
    """
    stem = Path(filename).stem
    # Try dash-separated numeric tokens
    parts = stem.split("-")
    for part in parts[1:]:           # Skip class prefix
        if part.isdigit():
            return part
    # Fallback: extract first long numeric sequence
    match = re.search(r"\d{4,}", stem)
    if match:
        return match.group(0)
    return stem   # Last resort: treat whole name as ID


# ─────────────────────────────────────────────────────────────────────────────
# Deduplication & Audit
# ─────────────────────────────────────────────────────────────────────────────

def collect_image_paths(root: str) -> List[Tuple[str, str, str]]:
    """
    Walk a split directory and return list of (path, class_name, split_name).
    Expects root/{class_name}/*.jpg structure.
    """
    split_name = Path(root).name
    records = []
    for cls in config.CLASSES:
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            logger.warning(f"Class folder not found: {cls_dir}")
            continue
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                records.append((os.path.join(cls_dir, fname), cls, split_name))
    return records


def deduplicate(
    train_paths: List[Tuple[str, str, str]],
    val_paths: List[Tuple[str, str, str]],
    test_paths: List[Tuple[str, str, str]],
    audit_path: str,
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """
    Two-layer deduplication:
      Layer 1: Exact hash (MD5 or pHash) deduplication within each split.
      Layer 2: Cross-split deduplication — remove from train/val anything whose
               hash appears in test (preserving test set integrity), then
               remove from train anything whose hash appears in val.

    Returns cleaned (train, val, test) path lists and writes audit report.
    """
    os.makedirs(os.path.dirname(audit_path), exist_ok=True)

    all_splits = {"train": train_paths, "val": val_paths, "test": test_paths}
    stats_before = {split: defaultdict(int) for split in all_splits}
    stats_after  = {split: defaultdict(int) for split in all_splits}
    dupe_report  = {split: defaultdict(list) for split in all_splits}

    # Count before
    for split, paths in all_splits.items():
        for path, cls, _ in paths:
            stats_before[split][cls] += 1

    # Build hash maps per split
    logger.info("Computing image hashes — this may take a few minutes …")
    hash_map: Dict[str, Dict[str, Tuple[str, str, str]]] = {s: {} for s in all_splits}
    cleaned: Dict[str, List[Tuple[str, str, str]]] = {}

    for split, paths in all_splits.items():
        seen: Dict[str, Tuple[str, str, str]] = {}
        kept = []
        for record in tqdm(paths, desc=f"Hashing {split}", unit="img", file=__import__('sys').stdout):
            path, cls, sname = record
            try:
                h = compute_hash(path)
            except Exception as e:
                logger.warning(f"Could not hash {path}: {e}. Skipping.")
                continue
            if h in seen:
                dupe_report[split][cls].append((path, seen[h][0]))
            else:
                seen[h] = record
                kept.append(record)
        hash_map[split] = {compute_hash(r[0]): r for r in kept}
        cleaned[split] = kept

    # Cross-split: remove from train/val if hash present in test
    test_hashes = set(hash_map["test"].keys())
    val_hashes  = set(hash_map["val"].keys())

    cross_dupes: Dict[str, List[str]] = defaultdict(list)

    def filter_against(source_list, reference_hashes, source_name, ref_name):
        out, removed = [], []
        for record in source_list:
            h = compute_hash(record[0])
            if h in reference_hashes:
                cross_dupes[source_name].append(record[0])
            else:
                out.append(record)
        return out

    cleaned["train"] = filter_against(cleaned["train"], test_hashes, "train", "test")
    cleaned["train"] = filter_against(cleaned["train"], val_hashes,  "train", "val")
    cleaned["val"]   = filter_against(cleaned["val"],   test_hashes, "val",   "test")

    # Count after
    for split, paths in cleaned.items():
        for path, cls, _ in paths:
            stats_after[split][cls] += 1

    # Write audit
    with open(audit_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("RETINAL OCT — DATA DEDUPLICATION AUDIT REPORT\n")
        f.write("=" * 70 + "\n\n")

        for split in ["train", "val", "test"]:
            total_before = sum(stats_before[split].values())
            total_after  = sum(stats_after[split].values())
            f.write(f"SPLIT: {split.upper()}\n")
            f.write(f"  Total images BEFORE deduplication: {total_before}\n")
            f.write(f"  Total images AFTER  deduplication: {total_after}\n")
            f.write(f"  Duplicates removed (within-split): {total_before - total_after}\n")
            f.write(f"  Cross-split duplicates removed   : {len(cross_dupes[split])}\n")
            f.write(f"  Per-class breakdown:\n")
            for cls in config.CLASSES:
                b = stats_before[split][cls]
                a = stats_after[split].get(cls, 0)
                f.write(f"    {cls:<10}  before={b:>6}  after={a:>6}  removed={b-a:>4}\n")
            f.write("\n")

            if dupe_report[split]:
                f.write(f"  Intra-split duplicates by class:\n")
                for cls, pairs in dupe_report[split].items():
                    f.write(f"    {cls}: {len(pairs)} duplicate pairs\n")
                f.write("\n")

        f.write("CROSS-SPLIT LEAKAGE REMOVED:\n")
        for split, files in cross_dupes.items():
            f.write(f"  {split}: {len(files)} images removed due to hash match in reference split\n")

        f.write("\nClass distributions AFTER deduplication:\n")
        for split in ["train", "val", "test"]:
            total = sum(stats_after[split].values()) or 1
            f.write(f"\n  {split.upper()}\n")
            for cls in config.CLASSES:
                n = stats_after[split].get(cls, 0)
                f.write(f"    {cls:<10} {n:>6}  ({100*n/total:5.1f}%)\n")

    logger.info(f"Audit report written to {audit_path}")
    return cleaned["train"], cleaned["val"], cleaned["test"]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class OCTDataset(Dataset):
    """
    PyTorch Dataset for OCT images.

    Args:
        records:    List of (image_path, class_name, split_name) tuples.
        transform:  torchvision transform pipeline.
        class_to_idx: mapping from class name → integer label.
    """

    def __init__(
        self,
        records: List[Tuple[str, str, str]],
        transform=None,
        class_to_idx: Optional[Dict[str, int]] = None,
    ):
        self.records = records
        self.transform = transform
        self.class_to_idx = class_to_idx or {c: i for i, c in enumerate(config.CLASSES)}
        self.labels = [self.class_to_idx[r[1]] for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        path, cls, _ = self.records[idx]
        label = self.labels[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def get_class_weights(self) -> np.ndarray:
        """Inverse-frequency class weights for loss weighting."""
        counts = np.bincount(self.labels, minlength=config.NUM_CLASSES).astype(float)
        counts = np.maximum(counts, 1.0)
        weights = 1.0 / counts
        weights /= weights.sum()
        return weights * config.NUM_CLASSES    # Scale so mean weight ≈ 1


# ─────────────────────────────────────────────────────────────────────────────
# Patient-aware splits using GroupKFold
# ─────────────────────────────────────────────────────────────────────────────

def patient_aware_split(
    records: List[Tuple[str, str, str]],
    n_splits: int = 5,
    fold: int = 0,
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """
    Split train records into train/val using GroupKFold on patient IDs
    so that images from the same patient never appear in both subsets.

    Args:
        records:  Full training records list.
        n_splits: Number of folds (5 → ~80/20 split).
        fold:     Which fold to use as validation.

    Returns:
        (train_records, val_records)
    """
    patient_ids = [extract_patient_id(Path(r[0]).name) for r in records]
    labels = [config.CLASSES.index(r[1]) for r in records]

    X = np.arange(len(records))
    y = np.array(labels)
    groups = np.array(patient_ids)

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X, y, groups))
    train_idx, val_idx = splits[fold]

    train_rec = [records[i] for i in train_idx]
    val_rec   = [records[i] for i in val_idx]

    n_train_patients = len(set(patient_ids[i] for i in train_idx))
    n_val_patients   = len(set(patient_ids[i] for i in val_idx))
    logger.info(
        f"Patient-aware split (fold {fold}/{n_splits}): "
        f"{len(train_rec)} train images / {n_train_patients} patients | "
        f"{len(val_rec)} val images / {n_val_patients} patients"
    )
    return train_rec, val_rec


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def make_weighted_sampler(dataset: OCTDataset) -> WeightedRandomSampler:
    """WeightedRandomSampler giving equal expected frequency to all classes."""
    class_weights = dataset.get_class_weights()
    sample_weights = np.array([class_weights[l] for l in dataset.labels], dtype=float)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def build_dataloaders(
    seed: int = 42,
    use_official_val: bool = True,
    fold: int = 0,
    skip_dedup: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, OCTDataset, OCTDataset, OCTDataset]:
    """
    Full pipeline:
      1. Collect paths from train/val/test directories.
      2. Deduplicate (two-layer) and write audit.
      3. Optionally apply patient-aware GroupKFold to the training set.
      4. Build transforms, Datasets, and DataLoaders.

    Args:
        seed:             RNG seed.
        use_official_val: If True, use the dataset's val/ split.
                          If False, create val from train via GroupKFold.
        fold:             GroupKFold fold index (only used when use_official_val=False).

    Returns:
        (train_loader, val_loader, test_loader, train_ds, val_ds, test_ds)
    """
    train_raw = collect_image_paths(config.TRAIN_DIR)
    val_raw   = collect_image_paths(config.VAL_DIR)
    test_raw  = collect_image_paths(config.TEST_DIR)

    logger.info(
        f"Raw counts — train: {len(train_raw)}, val: {len(val_raw)}, test: {len(test_raw)}"
    )

    if skip_dedup:
        import sys
        print("  [dedup] Skipped — using raw image lists.", flush=True)
        train_clean, val_clean, test_clean = train_raw, val_raw, test_raw
        os.makedirs(os.path.dirname(config.DATA_AUDIT_PATH), exist_ok=True)
        with open(config.DATA_AUDIT_PATH, "w") as _f:
            _f.write("Deduplication skipped (--skip-dedup flag).\n")
    else:
        train_clean, val_clean, test_clean = deduplicate(
            train_raw, val_raw, test_raw, config.DATA_AUDIT_PATH
        )

    if not use_official_val:
        # Merge official val back into train and re-split patient-aware
        combined = train_clean + val_clean
        train_clean, val_clean = patient_aware_split(combined, n_splits=5, fold=fold)

    train_tf = get_train_transforms(config.IMAGE_SIZE)
    val_tf   = get_val_transforms(config.IMAGE_SIZE)

    train_ds = OCTDataset(train_clean, transform=train_tf)
    val_ds   = OCTDataset(val_clean,   transform=val_tf)
    test_ds  = OCTDataset(test_clean,  transform=val_tf)

    sampler = make_weighted_sampler(train_ds) if config.USE_WEIGHTED_SAMPLER else None
    shuffle  = sampler is None

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE * 2,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE * 2,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )

    logger.info(
        f"Dataloaders ready — train: {len(train_ds)}, "
        f"val: {len(val_ds)}, test: {len(test_ds)}"
    )
    return train_loader, val_loader, test_loader, train_ds, val_ds, test_ds


def compute_dataset_stats(loader: DataLoader) -> Tuple[List[float], List[float]]:
    """
    Compute per-channel mean and std over the dataset.
    Use this to replace ImageNet stats with dataset-specific normalization.
    """
    mean = np.zeros(3)
    std  = np.zeros(3)
    n    = 0
    for imgs, _ in loader:
        imgs = imgs.numpy()                   # (B, C, H, W) — assumes ToTensor applied
        B = imgs.shape[0]
        mean += imgs.mean(axis=(0, 2, 3)) * B
        std  += imgs.std(axis=(0, 2, 3))  * B
        n    += B
    return (mean / n).tolist(), (std / n).tolist()