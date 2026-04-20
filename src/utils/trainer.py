"""
src/utils/trainer.py
--------------------
Training loop, validation loop, checkpoint management.

Design decisions:
  - Uses weighted CrossEntropyLoss to handle class imbalance
  - Saves 'best model' based on validation F1 (not accuracy) — more robust for imbalanced data
  - StepLR scheduler decays LR to help convergence in later epochs
  - tqdm progress bars so you can see training is alive
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score

from src.utils.metrics import compute_all_metrics, print_metrics
from configs.config import (
    LEARNING_RATE, WEIGHT_DECAY, NUM_EPOCHS,
    LR_STEP_SIZE, LR_GAMMA, CHECKPOINT_DIR
)


# ─── Trainer class ────────────────────────────────────────────────────────────

class Trainer:
    """
    Encapsulates the full training pipeline for the ResNet-50 model.

    Usage:
        trainer = Trainer(model, loaders, device, class_weights)
        history = trainer.train(num_epochs=20)
        trainer.load_best()
        test_metrics = trainer.evaluate(loaders['test'])
    """

    def __init__(self, model: nn.Module, loaders: dict,
                 device: torch.device, class_weights: torch.Tensor):
        self.model   = model
        self.loaders = loaders
        self.device  = device

        # ── Loss ──────────────────────────────────────────────────────────────
        # Weighted CE: penalises NORMAL misclassification more
        # because dataset has 3x more PNEUMONIA images
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device)
        )

        # ── Optimiser ─────────────────────────────────────────────────────────
        # Only optimise trainable params (frozen backbone excluded)
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = optim.Adam(
            trainable,
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

        # ── LR Scheduler ──────────────────────────────────────────────────────
        # Multiply LR by 0.1 every LR_STEP_SIZE epochs
        self.scheduler = StepLR(
            self.optimizer,
            step_size=LR_STEP_SIZE,
            gamma=LR_GAMMA
        )

        # ── State ─────────────────────────────────────────────────────────────
        self.best_val_f1   = 0.0
        self.best_epoch    = 0
        self.best_ckpt     = CHECKPOINT_DIR / "best_model.pth"
        self.history       = {
            "train_loss": [], "val_loss": [],
            "train_acc":  [], "val_acc":  [],
            "val_f1":     [], "lr":       [],
        }
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Single epoch train ─────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> tuple:
        """Run one training epoch. Returns (avg_loss, accuracy)."""
        self.model.train()
        running_loss = 0.0
        correct = total = 0

        pbar = tqdm(self.loaders["train"],
                    desc=f"Epoch {epoch:>3} [Train]",
                    leave=False, unit="batch")

        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)           # (B, 2) logits
            loss    = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds   = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    # ── Single epoch validation ────────────────────────────────────────────────

    def _val_epoch(self, epoch: int) -> tuple:
        """Run one validation epoch. Returns (avg_loss, accuracy, f1)."""
        self.model.eval()
        running_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            pbar = tqdm(self.loaders["val"],
                        desc=f"Epoch {epoch:>3} [Val  ]",
                        leave=False, unit="batch")

            for images, labels in pbar:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                loss    = self.criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = running_loss / len(all_labels)
        accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
        f1       = f1_score(all_labels, all_preds, zero_division=0)
        return avg_loss, accuracy, f1

    # ── Full training loop ────────────────────────────────────────────────────

    def train(self, num_epochs: int = NUM_EPOCHS) -> dict:
        """
        Run the full training loop for num_epochs.

        Saves the checkpoint whenever val F1 improves (best model = best F1,
        not best accuracy — more meaningful with class imbalance).

        Returns:
            history dict with train/val loss + accuracy per epoch
        """
        print(f"\n{'═' * 60}")
        print(f"  TRAINING — {num_epochs} epochs")
        print(f"{'═' * 60}")

        start_time = time.time()

        for epoch in range(1, num_epochs + 1):
            current_lr = self.optimizer.param_groups[0]["lr"]

            # ── Train ────────────────────────────────────────────────────────
            train_loss, train_acc = self._train_epoch(epoch)

            # ── Validate ─────────────────────────────────────────────────────
            val_loss, val_acc, val_f1 = self._val_epoch(epoch)

            # ── LR step ──────────────────────────────────────────────────────
            self.scheduler.step()

            # ── Log ──────────────────────────────────────────────────────────
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)
            self.history["val_f1"].append(val_f1)
            self.history["lr"].append(current_lr)

            marker = ""
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.best_epoch  = epoch
                self._save_checkpoint(epoch, val_f1)
                marker = "  ← best"

            print(
                f"  Ep {epoch:>3}/{num_epochs}  |  "
                f"Loss: {train_loss:.4f}/{val_loss:.4f}  |  "
                f"Acc: {train_acc:.4f}/{val_acc:.4f}  |  "
                f"Val F1: {val_f1:.4f}  |  "
                f"LR: {current_lr:.6f}{marker}"
            )

        elapsed = time.time() - start_time
        print(f"\n  Training complete in {elapsed/60:.1f} min")
        print(f"  Best val F1 = {self.best_val_f1:.4f} at epoch {self.best_epoch}")
        print(f"  Checkpoint  → {self.best_ckpt}")

        return self.history

    # ── Checkpoint helpers ────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, val_f1: float):
        """Save model state dict to disk."""
        torch.save({
            "epoch":     epoch,
            "val_f1":    val_f1,
            "state_dict": self.model.state_dict(),
        }, self.best_ckpt)

    def load_best(self):
        """Load the best checkpoint back into self.model."""
        ckpt = torch.load(self.best_ckpt, map_location=self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        print(f"\n  Loaded best checkpoint (epoch {ckpt['epoch']}, "
              f"val F1 = {ckpt['val_f1']:.4f})")

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, loader: DataLoader, split_name: str = "Test") -> dict:
        """
        Run inference on a DataLoader and compute all metrics.

        Returns:
            metrics dict (accuracy, precision, recall, f1, auc_roc)
        """
        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []

        with torch.no_grad():
            for images, labels in tqdm(loader, desc=f"  Evaluating [{split_name}]"):
                images = images.to(self.device)
                outputs = self.model(images)         # (B, 2) logits
                probs   = torch.softmax(outputs, dim=1)[:, 1]  # P(Pneumonia)

                all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)

        metrics = compute_all_metrics(y_true, y_pred, y_prob)
        print_metrics(metrics, model_name=f"ResNet-50 [{split_name}]")

        return metrics, y_true, y_pred, y_prob