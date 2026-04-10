"""
train.py — Main training script.

Usage:
    python train.py                     # 3-seed ensemble (default)
    python train.py --single-seed 42    # one seed only
    python train.py --loss weighted_ce  # override loss
    python train.py --skip-dedup        # skip hashing (faster start, no audit)
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import sys

import config
from dataset import build_dataloaders, OCTDataset
from model import (
    OCTClassifier,
    build_optimizer_stage1,
    build_optimizer_stage2,
    build_scheduler,
    freeze_backbone,
    save_checkpoint,
    unfreeze_last_blocks,
    export_onnx,
)
from utils.loss import build_loss
from utils.metrics import compute_epoch_metrics, format_metrics_report
from utils.viz import plot_training_curves


def p(msg):
    """Print and flush immediately so output appears in real time."""
    print(msg, flush=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    p(f"  [seed] Set to {seed}")


# ─────────────────────────────────────────────────────────────────────────────
# CSV logger
# ─────────────────────────────────────────────────────────────────────────────

class CSVLogger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self._header_written = os.path.exists(path)

    def log(self, row: dict):
        write_header = not self._header_written
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)


# ─────────────────────────────────────────────────────────────────────────────
# Early stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = config.EARLY_STOPPING_PATIENCE, mode: str = "max"):
        self.patience  = patience
        self.mode      = mode
        self.best      = -float("inf") if mode == "max" else float("inf")
        self.counter   = 0
        self.triggered = False

    def step(self, value: float) -> bool:
        improved = (self.mode == "max" and value > self.best) or \
                   (self.mode == "min" and value < self.best)
        if improved:
            self.best    = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ─────────────────────────────────────────────────────────────────────────────
# Single epoch
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader,
    loss_fn: nn.Module,
    optimizer,
    device: torch.device,
    scaler,
    is_train: bool = True,
    desc: str = "",
) -> Dict:
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_labels: List[int] = []
    all_preds:  List[int] = []
    n_batches   = 0

    bar = tqdm(loader, desc=desc, leave=True, dynamic_ncols=True, file=sys.stderr, mininterval=2.0)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, labels in bar:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train and scaler is not None:
                with autocast():
                    logits = model(imgs)
                    loss   = loss_fn(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_MAX_NORM)
                scaler.step(optimizer)
                scaler.update()
            elif is_train:
                logits = model(imgs)
                loss   = loss_fn(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_MAX_NORM)
                optimizer.step()
            else:
                logits = model(imgs)
                loss   = loss_fn(logits, labels)

            preds = logits.argmax(dim=1)
            total_loss += loss.item()
            all_labels += labels.cpu().tolist()
            all_preds  += preds.cpu().tolist()
            n_batches  += 1

            bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(n_batches, 1)
    return compute_epoch_metrics(all_labels, all_preds, avg_loss)


# ─────────────────────────────────────────────────────────────────────────────
# Train one seed
# ─────────────────────────────────────────────────────────────────────────────

def train_seed(seed: int, csv_logger: CSVLogger, device: torch.device,
               skip_dedup: bool = False, fast: bool = False) -> str:
    set_seed(seed)

    p("")
    p("=" * 62)
    p(f"  TRAINING  —  SEED {seed}")
    p("=" * 62)

    # ── Data ──────────────────────────────────────────────────────────────────
    p(f"\n[1/6] Building dataloaders (skip_dedup={skip_dedup}) …")
    p("      This step hashes every image for deduplication.")
    p("      On 84k images this takes ~2-5 min the first time.")
    p("      Use --skip-dedup to bypass (no audit report).")
    sys.stdout.flush()

    train_loader, val_loader, _, train_ds, val_ds, _ = build_dataloaders(
        seed=seed, skip_dedup=skip_dedup
    )

    # Fast mode: subsample to 200 images per class for smoke testing
    if os.environ.get("OCT_FAST_MODE") == "1":
        from torch.utils.data import Subset
        import collections
        def subsample(ds, n_per_class=200):
            per_class = collections.defaultdict(list)
            for i, lbl in enumerate(ds.labels):
                per_class[lbl].append(i)
            idxs = []
            for indices in per_class.values():
                idxs.extend(indices[:n_per_class])
            return Subset(ds, idxs)
        train_ds_sub = subsample(train_ds, 200)
        val_ds_sub   = subsample(val_ds,   50)
        from torch.utils.data import DataLoader as _DL
        train_loader = _DL(train_ds_sub, batch_size=config.BATCH_SIZE, shuffle=True,  num_workers=0)
        val_loader   = _DL(val_ds_sub,   batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
        p(f"      [fast] Subsampled to {len(train_ds_sub)} train / {len(val_ds_sub)} val")

    p(f"      train={len(train_ds):,}  val={len(val_ds):,}")

    class_weights_np = train_ds.get_class_weights()
    p(f"      class weights: { {c: f'{w:.3f}' for c, w in zip(config.CLASSES, class_weights_np)} }")

    # ── Model ─────────────────────────────────────────────────────────────────
    p(f"\n[2/6] Building model ({config.MODEL_NAME}) …")
    model   = OCTClassifier().to(device)
    loss_fn = build_loss(class_weights_np=class_weights_np, device=device).to(device)
    scaler  = GradScaler() if config.USE_AMP and device.type == "cuda" else None
    p(f"      Model ready. Device: {device}")

    best_metric = -float("inf")
    best_ckpt   = config.ENSEMBLE_CHECKPOINT_TEMPLATE.format(seed=seed)

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 1 — Head only
    # ─────────────────────────────────────────────────────────────────────────
    p(f"\n[3/6] Stage 1 — training head only ({config.FREEZE_BACKBONE_EPOCHS} epochs) …")
    freeze_backbone(model)
    optimizer = build_optimizer_stage1(model)
    scheduler = build_scheduler(optimizer, config.FREEZE_BACKBONE_EPOCHS)

    for epoch in range(1, config.FREEZE_BACKBONE_EPOCHS + 1):
        t0      = time.time()
        train_m = run_epoch(model, train_loader, loss_fn, optimizer, device, scaler,
                            is_train=True,  desc=f"S1 train e{epoch}")
        val_m   = run_epoch(model, val_loader,   loss_fn, None,      device, None,
                            is_train=False, desc=f"S1 val   e{epoch}")
        scheduler.step()

        elapsed = time.time() - t0
        p(f"  S1 e{epoch:02d}/{config.FREEZE_BACKBONE_EPOCHS}  "
          f"loss={train_m['loss']:.4f}/{val_m['loss']:.4f}  "
          f"f1={train_m['macro_f1']:.4f}/{val_m['macro_f1']:.4f}  "
          f"acc={train_m['accuracy']:.4f}/{val_m['accuracy']:.4f}  "
          f"({elapsed:.0f}s)")

        _log_csv(csv_logger, seed, 1, epoch, train_m, val_m)

        if val_m["macro_f1"] > best_metric:
            best_metric = val_m["macro_f1"]
            save_checkpoint(model, optimizer, epoch,
                            {"val_macro_f1": best_metric}, seed, best_ckpt)
            p(f"      ✓ checkpoint saved (val_f1={best_metric:.4f})")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 2 — Unfreeze last N blocks
    # ─────────────────────────────────────────────────────────────────────────
    remaining = config.MAX_EPOCHS - config.FREEZE_BACKBONE_EPOCHS
    p(f"\n[4/6] Stage 2 — fine-tuning last {config.UNFREEZE_BLOCKS} blocks "
      f"(up to {remaining} epochs, early-stop patience={config.EARLY_STOPPING_PATIENCE}) …")

    # Reload best stage-1 weights before unfreezing
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    p("      Best Stage-1 checkpoint loaded.")

    unfreeze_last_blocks(model, n_blocks=config.UNFREEZE_BLOCKS)
    optimizer  = build_optimizer_stage2(model)
    scheduler  = build_scheduler(optimizer, remaining)
    early_stop = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE, mode="max")

    for rel in range(1, remaining + 1):
        epoch   = config.FREEZE_BACKBONE_EPOCHS + rel
        t0      = time.time()
        train_m = run_epoch(model, train_loader, loss_fn, optimizer, device, scaler,
                            is_train=True,  desc=f"S2 train e{epoch}")
        val_m   = run_epoch(model, val_loader,   loss_fn, None,      device, None,
                            is_train=False, desc=f"S2 val   e{epoch}")
        scheduler.step()

        elapsed = time.time() - t0
        marker  = " ✓" if val_m["macro_f1"] > best_metric else ""
        p(f"  S2 e{epoch:02d}/{config.MAX_EPOCHS}  "
          f"loss={train_m['loss']:.4f}/{val_m['loss']:.4f}  "
          f"f1={train_m['macro_f1']:.4f}/{val_m['macro_f1']:.4f}  "
          f"acc={train_m['accuracy']:.4f}/{val_m['accuracy']:.4f}  "
          f"({elapsed:.0f}s){marker}")

        _log_csv(csv_logger, seed, 2, epoch, train_m, val_m)

        if val_m["macro_f1"] > best_metric:
            best_metric = val_m["macro_f1"]
            save_checkpoint(model, optimizer, epoch,
                            {"val_macro_f1": best_metric}, seed, best_ckpt)
            p(f"      ✓ checkpoint saved (val_f1={best_metric:.4f})")

        if early_stop.step(val_m["macro_f1"]):
            p(f"  Early stopping after {config.EARLY_STOPPING_PATIENCE} epochs "
              f"without improvement (best={best_metric:.4f}).")
            break

    p(f"\n  Seed {seed} complete — best val_macro_f1={best_metric:.4f}")
    p(f"  Checkpoint: {best_ckpt}")
    return best_ckpt


def _log_csv(csv_logger, seed, stage, epoch, train_m, val_m):
    row = dict(seed=seed, stage=stage, epoch=epoch,
               train_loss=round(train_m["loss"], 5),
               val_loss=round(val_m["loss"], 5),
               train_macro_f1=round(train_m["macro_f1"], 5),
               val_macro_f1=round(val_m["macro_f1"], 5),
               train_accuracy=round(train_m["accuracy"], 5),
               val_accuracy=round(val_m["accuracy"], 5))
    for cls in config.CLASSES:
        row[f"train_f1_{cls}"] = round(train_m["per_class_f1"].get(cls, 0), 5)
        row[f"val_f1_{cls}"]   = round(val_m["per_class_f1"].get(cls, 0), 5)
    csv_logger.log(row)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Retinal OCT Training Pipeline")
    parser.add_argument("--config",      default="config.py")
    parser.add_argument("--seeds",       nargs="+", type=int, default=config.ENSEMBLE_SEEDS)
    parser.add_argument("--loss",        choices=["focal", "weighted_ce"], default=config.LOSS_TYPE)
    parser.add_argument("--single-seed", type=int,  default=None,
                        help="Run only one seed instead of the full ensemble")
    parser.add_argument("--fast",        action="store_true",
                        help="Smoke-test mode: tiny subset, 2 epochs, 1 seed. Verifies pipeline end-to-end.")
    parser.add_argument("--skip-dedup",  action="store_true",
                        help="Skip image hashing / deduplication (much faster start)")
    args = parser.parse_args()

    config.LOSS_TYPE = args.loss
    seeds = [args.single_seed] if args.single_seed is not None else args.seeds

    if args.fast:
        p("  [fast mode] Overriding: 1 seed, 2 epochs, batch=8, 200 samples/class")
        seeds = [42]
        config.MAX_EPOCHS = 2
        config.FREEZE_BACKBONE_EPOCHS = 1
        config.BATCH_SIZE = 8
        config.EARLY_STOPPING_PATIENCE = 2
        args.skip_dedup = True
        os.environ["OCT_FAST_MODE"] = "1"   # read by dataset.py

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    p("")
    p("╔══════════════════════════════════════════════════════════╗")
    p("║       Retinal OCT Classification — Training Pipeline     ║")
    p("╚══════════════════════════════════════════════════════════╝")
    p(f"  Device  : {device}")
    p(f"  Model   : {config.MODEL_NAME}  ({config.IMAGE_SIZE}×{config.IMAGE_SIZE})")
    p(f"  Seeds   : {seeds}")
    p(f"  Loss    : {config.LOSS_TYPE}")
    p(f"  Epochs  : {config.MAX_EPOCHS} (stage1={config.FREEZE_BACKBONE_EPOCHS})")
    p(f"  Batch   : {config.BATCH_SIZE}")
    p(f"  Data    : {config.DATA_ROOT}")
    p("")

    # CPU speed warning
    if device.type == "cpu" and not getattr(args, "fast", False):
        p("")
        p("  ⚠  WARNING: Training on CPU.")
        p("  ⚠  EfficientNet-B3 on 75k images = ~20-40 min per epoch on CPU.")
        p("  ⚠  Full 3-seed ensemble could take 30-100+ hours.")
        p("")
        p("  Recommended options:")
        p("    python train.py --fast              # 2-epoch smoke test (~5 min)")
        p("    python train.py --single-seed 42    # 1 seed instead of 3")
        p("    python train.py --skip-dedup        # skip 4-min hashing step")
        p("")
        p("  If you have a GPU available, set CUDA_VISIBLE_DEVICES=0")
        p("  Continuing with CPU in 5 seconds  (Ctrl-C to cancel) …")
        import time as _t
        for i in range(5, 0, -1):
            print(f"  {i}…", end=" ", flush=True)
            _t.sleep(1)
        print()
        p("")

    # Verify data directories exist before doing anything else
    for d in [config.TRAIN_DIR, config.VAL_DIR, config.TEST_DIR]:
        if not os.path.isdir(d):
            p(f"ERROR: data directory not found: {d}")
            p(f"  Set DATA_ROOT env var or edit config.py  (current: {config.DATA_ROOT})")
            sys.exit(1)
    p("  ✓ Data directories found.")

    os.makedirs(config.RESULTS_DIR,     exist_ok=True)
    os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)

    csv_logger = CSVLogger(config.LOG_CSV_PATH)

    checkpoint_paths = []
    for i, seed in enumerate(seeds, 1):
        p(f"\n{'─'*62}")
        p(f"  Ensemble run {i}/{len(seeds)}")
        ckpt = train_seed(seed, csv_logger, device, skip_dedup=args.skip_dedup)
        checkpoint_paths.append(ckpt)

    # Save ensemble config
    p(f"\n[5/6] Saving ensemble config …")
    ensemble_cfg = {
        "seeds":       seeds,
        "checkpoints": checkpoint_paths,
        "model_name":  config.MODEL_NAME,
        "image_size":  config.IMAGE_SIZE,
        "classes":     config.CLASSES,
        "thresholds":  config.DEFAULT_THRESHOLDS,
    }
    os.makedirs(os.path.dirname(config.ENSEMBLE_CONFIG_PATH), exist_ok=True)
    with open(config.ENSEMBLE_CONFIG_PATH, "w") as f:
        json.dump(ensemble_cfg, f, indent=2)
    p(f"      Saved → {config.ENSEMBLE_CONFIG_PATH}")

    # ONNX export
    p(f"\n[6/6] Exporting ONNX …")
    try:
        from model import load_checkpoint
        model = load_checkpoint(checkpoint_paths[-1], device=device)
        export_onnx(model, device=device)
        p(f"      Saved → {config.ONNX_EXPORT_PATH}")
    except Exception as e:
        p(f"      ONNX export skipped: {e}")

    # Training curves
    try:
        plot_training_curves(config.LOG_CSV_PATH, config.RESULTS_DIR)
        p(f"      Training curves saved to {config.RESULTS_DIR}/")
    except Exception as e:
        p(f"      Could not plot training curves: {e}")

    p("")
    p("╔══════════════════════════════════════════════════════════╗")
    p("║  Training complete!                                      ║")
    p("║  Next step:  python evaluate.py                          ║")
    p("╚══════════════════════════════════════════════════════════╝")
    p("")


if __name__ == "__main__":
    main()