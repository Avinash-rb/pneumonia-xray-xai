"""
notebooks/eda.py
----------------

What this does:
  1. Dataset size and class distribution
  2. Sample grid of Normal vs Pneumonia X-rays
  3. Image size distribution (some X-rays may be different resolutions)
  4. Pixel intensity distribution per class
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from PIL import Image
from collections import defaultdict
import random

from configs.config import (
    KAGGLE_TRAIN_DIR, KAGGLE_TEST_DIR, CLASSES, PLOTS_DIR
)


def count_images(split_dir: Path) -> dict:
    counts = {}
    for cls in CLASSES:
        cls_dir = split_dir / cls
        n = len(list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.jpg")) +
                list(cls_dir.glob("*.png")))
        counts[cls] = n
    return counts


def plot_class_distribution():
    """Bar chart of class counts across splits."""
    splits = {
        "Train": KAGGLE_TRAIN_DIR,
        "Test":  KAGGLE_TEST_DIR,
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Dataset Class Distribution", fontsize=13, fontweight="bold")

    colors = {"NORMAL": "#185FA5", "PNEUMONIA": "#D85A30"}

    for ax, (split_name, split_dir) in zip(axes, splits.items()):
        counts = count_images(split_dir)
        bars = ax.bar(counts.keys(), counts.values(),
                      color=[colors[c] for c in counts.keys()], width=0.5)
        ax.set_title(f"{split_name} split  (total: {sum(counts.values())})")
        ax.set_ylabel("Number of images")

        for bar, (cls, n) in zip(bars, counts.items()):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                    str(n), ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / "eda_class_distribution.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"  Saved → {path}")
    plt.close()


def plot_sample_images(n_per_class: int = 4):
    """Grid of sample X-rays from each class."""
    fig, axes = plt.subplots(2, n_per_class, figsize=(4 * n_per_class, 9))
    fig.suptitle("Sample Chest X-Rays", fontsize=13, fontweight="bold")

    for row_idx, cls in enumerate(CLASSES):
        cls_dir = KAGGLE_TRAIN_DIR / cls
        images  = list(cls_dir.glob("*.jpeg"))[:n_per_class]

        for col_idx, img_path in enumerate(images):
            img = Image.open(img_path).convert("L")   # Grayscale
            axes[row_idx, col_idx].imshow(img, cmap="gray")
            axes[row_idx, col_idx].set_title(cls if col_idx == 0 else "", fontsize=11)
            axes[row_idx, col_idx].axis("off")

    plt.tight_layout()
    path = PLOTS_DIR / "eda_sample_images.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"  Saved → {path}")
    plt.close()


def plot_intensity_distribution(n_samples: int = 100):
    """Pixel intensity histogram per class — shows brightness differences."""
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {"NORMAL": "#185FA5", "PNEUMONIA": "#D85A30"}

    for cls in CLASSES:
        cls_dir  = KAGGLE_TRAIN_DIR / cls
        all_imgs = list(cls_dir.glob("*.jpeg"))
        sample   = random.sample(all_imgs, min(n_samples, len(all_imgs)))
        pixels   = []

        for img_path in sample:
            img = np.array(Image.open(img_path).convert("L").resize((224, 224)))
            pixels.extend(img.flatten().tolist())

        ax.hist(pixels, bins=50, alpha=0.6, density=True,
                label=cls, color=colors[cls])

    ax.set_xlabel("Pixel intensity (0–255)")
    ax.set_ylabel("Density")
    ax.set_title("Pixel Intensity Distribution by Class", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    path = PLOTS_DIR / "eda_intensity_distribution.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"  Saved → {path}")
    plt.close()


if __name__ == "__main__":
    print("\nRunning EDA ...")

    print("\nClass distribution:")
    for split_name, split_dir in [("Train", KAGGLE_TRAIN_DIR), ("Test", KAGGLE_TEST_DIR)]:
        counts = count_images(split_dir)
        total  = sum(counts.values())
        print(f"  {split_name}: " + " | ".join(f"{c}: {n} ({n/total:.1%})"
                                                  for c, n in counts.items()))

    print("\nGenerating EDA plots ...")
    plot_class_distribution()
    plot_sample_images()
    plot_intensity_distribution()

    print("\nEDA complete. See outputs/plots/ for figures.")