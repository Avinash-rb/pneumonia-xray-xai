"""
src/models/svm_baseline.py
--------------------------
Classical ML baseline: SVM classifier on HOG (Histogram of Oriented Gradients) features.


HOG features:
    - Describe local texture / edge patterns in cells of pixels
    - Classic pre-deep-learning approach for image classification
    - Fast to compute, interpretable, no GPU needed
    - But loses spatial context and struggles with subtle findings
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pickle
import cv2
from pathlib import Path
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from configs.config import (
    KAGGLE_TRAIN_DIR, KAGGLE_TEST_DIR,
    SVM_HOG_ORIENTATIONS, SVM_HOG_PPC, SVM_HOG_CPB,
    SVM_C, SVM_KERNEL, SVM_IMG_SIZE_HOG,
    CLASSES, CHECKPOINT_DIR
)


# ─── HOG feature extractor ────────────────────────────────────────────────────

def extract_hog_features(image_path: Path, img_size: tuple = SVM_IMG_SIZE_HOG) -> np.ndarray:
    """
    Extract HOG feature vector from a single image.

    Steps:
        1. Read image in grayscale (X-rays are grayscale anyway)
        2. Resize to a fixed size for consistent feature length
        3. Compute HOG descriptor

    Args:
        image_path : Path to image file
        img_size   : (H, W) to resize image before HOG

    Returns:
        1-D numpy array of HOG features
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img = cv2.resize(img, img_size)

    # Compute HOG using OpenCV
    win_size  = img_size
    block_size = (SVM_HOG_CPB[0] * SVM_HOG_PPC[0] * 2,
                  SVM_HOG_CPB[1] * SVM_HOG_PPC[1] * 2)
    block_stride = (SVM_HOG_PPC[0], SVM_HOG_PPC[1])
    cell_size  = SVM_HOG_PPC
    n_bins     = SVM_HOG_ORIENTATIONS

    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, n_bins)
    features = hog.compute(img).flatten()
    return features


def load_split_features(split_dir: Path, split_name: str = "train") -> tuple:
    """
    Load all images from a split folder and extract HOG features.

    Args:
        split_dir  : Path containing NORMAL/ and PNEUMONIA/ subfolders
        split_name : Used for progress bar label

    Returns:
        X : np.ndarray of shape (N, feature_dim)
        y : np.ndarray of shape (N,) with class indices
    """
    X, y = [], []
    class_to_idx = {"NORMAL": 0, "PNEUMONIA": 1}

    for class_name, label in class_to_idx.items():
        class_dir = split_dir / class_name
        image_paths = list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.jpg")) + \
                      list(class_dir.glob("*.png"))

        desc = f"  HOG [{split_name}] {class_name}"
        for img_path in tqdm(image_paths, desc=desc):
            try:
                features = extract_hog_features(img_path)
                X.append(features)
                y.append(label)
            except Exception as e:
                print(f"  Skipping {img_path.name}: {e}")

    return np.array(X), np.array(y)


# ─── SVM Model ────────────────────────────────────────────────────────────────

def build_svm_pipeline() -> Pipeline:
    """
    Build an sklearn Pipeline:
        StandardScaler → SVM(RBF kernel)

    StandardScaler is critical — HOG values vary widely and SVM is
    sensitive to feature scale.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC(C=SVM_C, kernel=SVM_KERNEL, probability=True, random_state=42)),
    ])


def train_svm() -> dict:
    """
    Full SVM training pipeline:
        1. Extract HOG features from train set
        2. Fit StandardScaler + SVM
        3. Evaluate on test set
        4. Save model to disk

    Returns:
        dict with 'model', 'train_accuracy', 'test_accuracy', 'report'
    """
    print("\n" + "═" * 60)
    print("  SVM BASELINE TRAINING")
    print("═" * 60)

    # ── Feature extraction ────────────────────────────────────────────────────
    print("\nExtracting HOG features from training set ...")
    X_train, y_train = load_split_features(KAGGLE_TRAIN_DIR, "train")
    print(f"  Train features : {X_train.shape}  (N_samples × feature_dim)")

    print("\nExtracting HOG features from test set ...")
    X_test, y_test = load_split_features(KAGGLE_TEST_DIR, "test")
    print(f"  Test features  : {X_test.shape}")

    # ── Training ──────────────────────────────────────────────────────────────
    print("\nFitting SVM ... (this takes 3-10 minutes)")
    model = build_svm_pipeline()
    model.fit(X_train, y_train)

    # ── Evaluation ────────────────────────────────────────────────────────────
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_preds = model.predict(X_test)
    test_acc  = accuracy_score(y_test, test_preds)
    report    = classification_report(y_test, test_preds, target_names=CLASSES)

    print(f"\n{'─' * 40}")
    print(f"  Train accuracy : {train_acc:.4f}")
    print(f"  Test accuracy  : {test_acc:.4f}")
    print(f"\nClassification Report:\n{report}")

    # ── Save model ────────────────────────────────────────────────────────────
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = CHECKPOINT_DIR / "svm_baseline.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n  Model saved → {save_path}")

    return {
        "model":          model,
        "train_accuracy": train_acc,
        "test_accuracy":  test_acc,
        "report":         report,
        "X_test":         X_test,
        "y_test":         y_test,
    }


def load_svm(path: Path = None) -> Pipeline:
    """Load a saved SVM model from disk."""
    if path is None:
        path = CHECKPOINT_DIR / "svm_baseline.pkl"
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"SVM loaded from {path}")
    return model


def predict_svm(model: Pipeline, image_path: Path) -> dict:
    """
    Predict a single image using the SVM model.

    Returns:
        dict with 'label', 'class_name', 'probabilities'
    """
    features = extract_hog_features(image_path).reshape(1, -1)
    label    = model.predict(features)[0]
    probs    = model.predict_proba(features)[0]
    return {
        "label":         label,
        "class_name":    CLASSES[label],
        "probabilities": dict(zip(CLASSES, probs.tolist())),
    }


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = train_svm()
    print(f"\nFinal SVM test accuracy: {results['test_accuracy']:.4f}")