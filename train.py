"""
train.py
--------
Main entry point for training.

Usage:
    # Train ResNet-50 (default)
    python train.py

    # Train ResNet-50 with custom settings
    python train.py --epochs 25 --lr 0.00005 --batch-size 16

    # Train SVM baseline
    python train.py --model svm

    # Train both (for comparison table)
    python train.py --model both
"""

import argparse
import random
import numpy as np
import torch
from pathlib import Path

# ── Add project root to path ──────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent))

from configs import config
from src.data.dataloader import get_dataloaders
from src.models.resnet_model import build_model
from src.models.svm_baseline import train_svm
from src.utils.trainer import Trainer
from src.utils.metrics import (
    plot_confusion_matrix, plot_roc_curve,
    plot_learning_curves, save_comparison_table
)
from src.utils.logger import Logger


# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─── ResNet training ──────────────────────────────────────────────────────────

def train_resnet(args, logger: Logger) -> dict:
    """Full ResNet-50 training + evaluation pipeline."""

    # ── Data ──────────────────────────────────────────────────────────────────
    loaders = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=config.NUM_WORKERS,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model, device = build_model()

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        loaders=loaders,
        device=device,
        class_weights=loaders["class_weights"],
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    history = trainer.train(num_epochs=args.epochs)

    # ── Log training curves ───────────────────────────────────────────────────
    print("\nGenerating training plots ...")
    plot_learning_curves(history, save=True)
    for epoch_idx, (tl, vl, ta, va) in enumerate(zip(
        history["train_loss"], history["val_loss"],
        history["train_acc"],  history["val_acc"]
    )):
        logger.log({
            "epoch":      epoch_idx + 1,
            "train/loss": tl, "val/loss": vl,
            "train/acc":  ta, "val/acc":  va,
        }, step=epoch_idx + 1)

    # ── Load best checkpoint + evaluate ───────────────────────────────────────
    print("\nLoading best checkpoint for final evaluation ...")
    trainer.load_best()

    test_metrics, y_true, y_pred, y_prob = trainer.evaluate(
        loaders["test"], split_name="Test"
    )

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating evaluation plots ...")
    plot_confusion_matrix(y_true, y_pred, model_name="ResNet-50", save=True)

    logger.log_metrics(test_metrics, prefix="test")
    logger.log_image("plots/confusion_matrix",
                     config.PLOTS_DIR / "confusion_matrix_resnet-50.png")

    return {
        "model":    model,
        "device":   device,
        "metrics":  test_metrics,
        "y_true":   y_true,
        "y_pred":   y_pred,
        "y_prob":   y_prob,
        "history":  history,
    }


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Medical X-Ray Diagnosis — Training")
    parser.add_argument("--model",      type=str,   default="resnet",
                        choices=["resnet", "svm", "both"],
                        help="Which model to train")
    parser.add_argument("--epochs",     type=int,   default=config.NUM_EPOCHS)
    parser.add_argument("--lr",         type=float, default=config.LEARNING_RATE)
    parser.add_argument("--batch-size", type=int,   default=config.BATCH_SIZE)
    parser.add_argument("--no-wandb",   action="store_true",
                        help="Disable W&B even if USE_WANDB=True in config")
    args = parser.parse_args()

    # Override config values from CLI args
    config.NUM_EPOCHS    = args.epochs
    config.LEARNING_RATE = args.lr
    config.BATCH_SIZE    = args.batch_size
    if args.no_wandb:
        config.USE_WANDB = False

    set_seed()

    print("\n" + "█" * 60)
    print("  MEDICAL X-RAY DIAGNOSIS — TRAINING")
    print("█" * 60)
    print(f"  Model      : {args.model}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  LR         : {args.lr}")
    print(f"  Batch size : {args.batch_size}")

    logger = Logger(config_dict={
        "model":      args.model,
        "epochs":     args.epochs,
        "lr":         args.lr,
        "batch_size": args.batch_size,
    })

    all_results = {}

    # ── SVM ───────────────────────────────────────────────────────────────────
    if args.model in ("svm", "both"):
        svm_results = train_svm()
        all_results["SVM + HOG"] = svm_results

    # ── ResNet ────────────────────────────────────────────────────────────────
    if args.model in ("resnet", "both"):
        resnet_results = train_resnet(args, logger)
        all_results["ResNet-50"] = resnet_results["metrics"]

    # ── Comparison table (when both models are run) ────────────────────────────
    if args.model == "both" and len(all_results) == 2:
        print("\nGenerating model comparison table ...")

        # ROC curve for ResNet only (SVM predict_proba is slow on full test set)
        plot_roc_curve(
            y_true=resnet_results["y_true"],
            y_prob_dict={"ResNet-50": resnet_results["y_prob"]},
            save=True,
        )

        save_comparison_table(all_results)

    logger.finish()
    print("\n  All done! Check outputs/ folder for plots, checkpoints, and results.")


if __name__ == "__main__":
    main()