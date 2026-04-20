# 🫁 Medical X-Ray Diagnosis with Explainable AI (XAI)

**Deep Learning Course Project | ResNet-50 + Grad-CAM**

This project implements a clinical-grade Machine Learning pipeline to detect pneumonia from frontal chest X-rays. It scientifically compares a classical SVM baseline against a fine-tuned Deep Learning (ResNet-50) architecture. To ensure the model's predictions are transparent and medically trustworthy, the pipeline includes a custom-built Explainable AI (Grad-CAM) module that visually maps the specific lung opacities driving the diagnosis.

### 🏆 Key Performance Metrics

- **Model:** Fine-Tuned ResNet-50 (ImageNet weights)
- **Test Accuracy:** 93.59%
- **Clinical Sensitivity (Recall):** 96.41% (Crucial for minimizing false negatives in medical contexts)
- **AUC-ROC:** 0.9805

---

## 📁 Project Structure

    medical_xray_diagnosis/
    ├── configs/
    │   └── config.py              # All hyperparameters in one place
    ├── data/
    │   ├── raw/                   # Kaggle dataset
    │   └── processed/             # Auto-generated splits
    ├── src/
    │   ├── data/
    │   │   ├── dataset.py         # Custom PyTorch Dataset + augmentations
    │   │   └── dataloader.py      # DataLoader factory
    │   ├── models/
    │   │   ├── resnet_model.py    # ResNet-50 transfer learning model
    │   │   └── svm_baseline.py    # Classical ML baseline (SVM + HOG)
    │   └── utils/
    │       ├── trainer.py         # PyTorch training loop
    │       ├── metrics.py         # Accuracy, F1, AUC-ROC calculations
    │       └── logger.py          # Custom logging
    ├── notebooks/
    │   └── eda.ipynb              # Exploratory Data Analysis
    ├── outputs/
    │   ├── checkpoints/           # Saved model weights (.pth)
    │   ├── plots/                 # Grad-CAMs, Loss curves, ROC
    │   └── results/               # CSV of all run metrics
    ├── train.py                   # Main training entry point
    ├── evaluate.py                # Run evaluation + generate plots
    ├── predict.py                 # Single image inference with Grad-CAM
    └── requirements.txt

---

## ⚙️ Setup & Installation

**1. Install Dependencies**

    pip install -r requirements.txt

**2. Download Dataset**
The dataset is sourced from the [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) challenge.

    kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
    unzip chest-xray-pneumonia.zip -d ./data/raw/

---

## 🚀 Usage

**Train the Deep Learning Model (ResNet-50)**

    python train.py --model resnet --epochs 20 --lr 0.0001

**Train the Classical Baseline (SVM)**

    python train.py --model svm

**Evaluate the Model**

    python evaluate.py --checkpoint outputs/checkpoints/best_model.pth

**Predict on a Single Image (Generates Grad-CAM Overlay)**

    python predict.py --image path/to/xray.jpg
