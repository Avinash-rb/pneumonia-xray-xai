"""
evaluate.py
-----------
Load a saved checkpoint and run full evaluation — all metrics + all plots.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint outputs/checkpoints/best_model.pth
"""

import sys
import argparse
import numpy as np
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from configs import config
from src.data.dataloader import get_dataloaders
from src.models.resnet_model import build_model
from src.utils.metrics import (
    compute_all_metrics, print_metrics,
    plot_confusion_matrix, plot_roc_curve, save_comparison_table
)
from tqdm import tqdm


def evaluate_checkpoint(checkpoint_path: Path):
    print(f"\nLoading checkpoint: {checkpoint_path}")
    model, device = build_model()

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print(f"  Checkpoint epoch : {ckpt.get('epoch', 'N/A')}")
    print(f"  Val F1 at save   : {ckpt.get('val_f1', 'N/A'):.4f}")

    loaders = get_dataloaders()
    test_loader = loaders["test"]

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="  Running inference"):
            images  = images.to(device)
            outputs = model(images)
            probs   = torch.softmax(outputs, dim=1)[:, 1]
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    metrics = compute_all_metrics(y_true, y_pred, y_prob)
    print_metrics(metrics, model_name="ResNet-50 [Test]")

    print("\nGenerating plots ...")
    plot_confusion_matrix(y_true, y_pred, model_name="ResNet-50", save=True)
    plot_roc_curve(y_true, {"ResNet-50": y_prob}, save=True)

    save_comparison_table({"ResNet-50": metrics})

    print("\n  Evaluation complete! See outputs/plots/ and outputs/results/")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str,
                        default=str(config.CHECKPOINT_DIR / "best_model.pth"))
    args = parser.parse_args()
    evaluate_checkpoint(Path(args.checkpoint))