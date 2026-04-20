"""
configs/config.py
-----------------
Single source of truth for all hyperparameters and paths.
Change values here — everything else reads from this file.
"""

import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────

ROOT_DIR       = Path(__file__).parent.parent
DATA_RAW_DIR   = ROOT_DIR / "data" / "raw"
DATA_PROC_DIR  = ROOT_DIR / "data" / "processed"
CHECKPOINT_DIR = ROOT_DIR / "outputs" / "checkpoints"
PLOTS_DIR      = ROOT_DIR / "outputs" / "plots"
RESULTS_DIR    = ROOT_DIR / "outputs" / "results"

# Kaggle dataset unpacks into this structure:
# data/raw/chest_xray/train/  NORMAL/ + PNEUMONIA/
# data/raw/chest_xray/val/    NORMAL/ + PNEUMONIA/
# data/raw/chest_xray/test/   NORMAL/ + PNEUMONIA/
KAGGLE_TRAIN_DIR = DATA_RAW_DIR / "chest_xray" / "train"
KAGGLE_VAL_DIR   = DATA_RAW_DIR / "chest_xray" / "val"
KAGGLE_TEST_DIR  = DATA_RAW_DIR / "chest_xray" / "test"

# ─── Classes ──────────────────────────────────────────────────────────────────

CLASSES     = ["NORMAL", "PNEUMONIA"]
NUM_CLASSES = len(CLASSES)

# ─── Image settings ───────────────────────────────────────────────────────────

IMG_SIZE    = 224          # ResNet-50 expects 224×224
IMG_MEAN    = [0.485, 0.456, 0.406]   # ImageNet mean (reuse for chest X-rays)
IMG_STD     = [0.229, 0.224, 0.225]   # ImageNet std

# ─── Training hyperparameters ─────────────────────────────────────────────────

BATCH_SIZE      = 32
NUM_EPOCHS      = 20
LEARNING_RATE   = 1e-4          # For fine-tuning; pre-trained backbone
WEIGHT_DECAY    = 1e-4
LR_STEP_SIZE    = 7             # StepLR scheduler: decay every N epochs
LR_GAMMA        = 0.1           # Multiply LR by this at each step
DROPOUT_RATE    = 0.5
NUM_WORKERS     = 4             # DataLoader workers (set 0 on Windows)

# ─── Class imbalance handling ─────────────────────────────────────────────────
# Dataset has ~3× more PNEUMONIA than NORMAL images.
# We weight the loss to penalise NORMAL misclassification more.
# Weights are inversely proportional to class frequency.
CLASS_WEIGHTS = [3.0, 1.0]      # [NORMAL weight, PNEUMONIA weight]

# ─── Model ────────────────────────────────────────────────────────────────────

BACKBONE         = "resnet50"   # torchvision model name
PRETRAINED       = True         # Use ImageNet weights
UNFREEZE_LAYER4  = True         # Fine-tune last ResNet block (layer4)

# ─── Augmentation ─────────────────────────────────────────────────────────────

# Applied only during training
AUG_HFLIP_PROB    = 0.5
AUG_ROTATION_DEG  = 10
AUG_BRIGHTNESS    = 0.2
AUG_CONTRAST      = 0.2

# ─── SVM Baseline ─────────────────────────────────────────────────────────────

SVM_HOG_ORIENTATIONS  = 9
SVM_HOG_PPC           = (8, 8)    # Pixels per cell
SVM_HOG_CPB           = (2, 2)    # Cells per block
SVM_C                 = 1.0
SVM_KERNEL            = "rbf"
SVM_IMG_SIZE_HOG      = (128, 128) # Smaller for HOG speed

# ─── Logging ──────────────────────────────────────────────────────────────────

USE_WANDB       = False         # Set True if you have W&B account
WANDB_PROJECT   = "medical-xray-diagnosis"
WANDB_ENTITY    = None          # Your W&B username

# ─── Reproducibility ──────────────────────────────────────────────────────────

SEED = 42