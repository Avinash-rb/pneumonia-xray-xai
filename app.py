"""
app.py
------
Streamlit web application for Medical X-Ray Diagnosis with Explainable AI.

Run:
    streamlit run app.py

Features:
    1. Upload a chest X-ray → get diagnosis + confidence
    2. Grad-CAM heatmap showing WHICH regions influenced the prediction
    3. Side-by-side model comparison (SVM vs ResNet-50)
    4. Full metrics dashboard with confusion matrix and ROC curve
    5. Clean, deployable UI

Deploy to HuggingFace Spaces:
    - Push entire project folder to a HF Space repo
    - Set app_file = app.py in README.md
"""

import sys
import pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import cv2

from configs import config
from src.models.resnet_model import build_model
from src.data.dataset import get_eval_transforms
from src.utils.gradcam import GradCAM, heatmap_to_overlay, run_gradcam
from src.models.svm_baseline import extract_hog_features


# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Medical X-Ray Diagnosis | XAI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        font-size: 2rem; font-weight: 700;
        background: linear-gradient(90deg, #185FA5, #D85A30);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #888; font-size: 0.95rem; margin-bottom: 2rem; }
    .metric-card {
        background: #f8f9fa; border-radius: 12px;
        padding: 1.2rem; text-align: center;
        border: 1px solid #e9ecef;
    }
    .metric-value { font-size: 2rem; font-weight: 700; }
    .metric-label { font-size: 0.8rem; color: #888; margin-top: 0.2rem; }
    .prediction-normal { color: #185FA5; }
    .prediction-pneumonia { color: #D85A30; }
    .info-box {
        background: #e8f4fd; border-left: 4px solid #185FA5;
        padding: 0.8rem 1rem; border-radius: 0 8px 8px 0;
        margin: 0.8rem 0; font-size: 0.9rem;
    }
    .warn-box {
        background: #fff3cd; border-left: 4px solid #ffc107;
        padding: 0.8rem 1rem; border-radius: 0 8px 8px 0;
        margin: 0.8rem 0; font-size: 0.9rem;
    }
    div[data-testid="stProgress"] > div { background: #185FA5; }
</style>
""", unsafe_allow_html=True)


# ─── Load models (cached so they only load once) ──────────────────────────────

@st.cache_resource
def load_resnet():
    """Load ResNet-50 + best checkpoint. Cached across reruns."""
    checkpoint_path = config.CHECKPOINT_DIR / "best_model.pth"
    if not checkpoint_path.exists():
        return None, None

    model, device = build_model()
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, device


@st.cache_resource
def load_svm():
    """Load SVM model. Cached across reruns."""
    svm_path = config.CHECKPOINT_DIR / "svm_baseline.pkl"
    if not svm_path.exists():
        return None
    with open(svm_path, "rb") as f:
        return pickle.load(f)


# ─── Prediction helpers ───────────────────────────────────────────────────────

def predict_resnet(model, device, img_pil: Image.Image) -> dict:
    """Run ResNet inference on a PIL image."""
    transform  = get_eval_transforms()
    img_tensor = transform(img_pil.resize((224, 224))).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = probs.argmax()
    return {
        "label":         config.CLASSES[pred_idx],
        "pred_idx":      int(pred_idx),
        "confidence":    float(probs[pred_idx]),
        "probabilities": {cls: float(p) for cls, p in zip(config.CLASSES, probs)},
        "tensor":        img_tensor,
    }


def predict_svm(svm_model, img_pil: Image.Image) -> dict:
    """Run SVM inference on a PIL image."""
    # Save temp file for HOG extraction (expects file path)
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        img_pil.convert("RGB").save(tmp.name)
        tmp_path = tmp.name

    try:
        features = extract_hog_features(Path(tmp_path)).reshape(1, -1)
        label    = svm_model.predict(features)[0]
        probs    = svm_model.predict_proba(features)[0]
    finally:
        os.unlink(tmp_path)

    return {
        "label":         config.CLASSES[label],
        "pred_idx":      int(label),
        "confidence":    float(probs[label]),
        "probabilities": {cls: float(p) for cls, p in zip(config.CLASSES, probs)},
    }


def generate_gradcam_streamlit(model, device, img_pil: Image.Image,
                                pred_idx: int) -> tuple:
    """
    Generate Grad-CAM overlay for the Streamlit app.
    Returns (overlay_rgb, heatmap) as numpy arrays.
    """
    img_resized = img_pil.resize((224, 224)).convert("RGB")
    img_rgb     = np.array(img_resized)

    transform   = get_eval_transforms()
    img_tensor  = transform(img_resized).unsqueeze(0).to(device)
    img_tensor.requires_grad_(True)

    cam = GradCAM(model, target_layer=model.layer4[-1])
    heatmap, _, _ = cam(img_tensor, class_idx=pred_idx)
    cam.remove_hooks()

    overlay = heatmap_to_overlay(img_rgb, heatmap, alpha=0.45)
    return overlay, heatmap, img_rgb


# ─── Confidence bar helper ────────────────────────────────────────────────────

def render_confidence_bars(probabilities: dict):
    """Render styled confidence bars for each class."""
    colors = {"NORMAL": "#185FA5", "PNEUMONIA": "#D85A30"}
    for cls, prob in probabilities.items():
        col1, col2 = st.columns([2, 8])
        col1.write(f"**{cls}**")
        col2.progress(prob, text=f"{prob:.1%}")


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/2/2d/Chest_Xray_PA_3-8-2010.png/220px-Chest_Xray_PA_3-8-2010.png",
                 caption="Example Chest X-Ray", use_column_width=True)

        st.markdown("### ⚙️ Settings")
        alpha = st.slider("Grad-CAM opacity", 0.1, 0.9, 0.45, 0.05,
                          help="How strongly to blend the heatmap over the X-ray")

        colormap_name = st.selectbox(
            "Heatmap colormap",
            ["JET (Red-Blue)", "VIRIDIS", "HOT", "COOL"],
            index=0,
        )
        colormap_map = {
            "JET (Red-Blue)": cv2.COLORMAP_JET,
            "VIRIDIS":        cv2.COLORMAP_VIRIDIS,
            "HOT":            cv2.COLORMAP_HOT,
            "COOL":           cv2.COLORMAP_COOL,
        }
        colormap = colormap_map[colormap_name]

        show_both = st.checkbox("Show Grad-CAM for both classes", value=False,
                                help="Generates a second heatmap for the opposite class (contrastive)")

        st.markdown("---")
        st.markdown("### 📊 Model Info")
        st.markdown("""
| Model | Test Acc | AUC-ROC |
|-------|----------|---------|
| ResNet-50 | **93.59%** | **0.9805** |
| SVM + HOG | 75.32% | — |
        """)
        st.markdown("---")
        st.markdown("""
<div style='font-size:0.8rem; color:#888;'>
⚠️ <b>Disclaimer</b>: This tool is for educational purposes only.
Not a substitute for professional medical diagnosis.
</div>
""", unsafe_allow_html=True)

    return alpha, colormap, show_both


# ─── Tab 1: Diagnosis ─────────────────────────────────────────────────────────

def render_diagnosis_tab(model, device, svm_model):
    st.markdown("Upload a chest X-ray image to get an AI diagnosis with visual explanation.")

    st.markdown("""
<div class='info-box'>
💡 <b>Tip:</b> The Grad-CAM heatmap shows <i>where</i> the model looked to make its decision.
Red regions = high attention, Blue = low attention.
For pneumonia, the model should focus on the lung fields — not the background.
</div>
""", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload Chest X-Ray",
        type=["jpg", "jpeg", "png"],
        help="Upload a frontal (PA or AP) chest X-ray in JPEG or PNG format"
    )

    if uploaded_file is None:
        st.info("👆 Upload an X-ray image to get started.")
        return

    img_pil = Image.open(uploaded_file).convert("RGB")
    alpha, colormap, show_both = st.session_state.get("sidebar_settings",
                                                       (0.45, cv2.COLORMAP_JET, False))

    # ── Run predictions ────────────────────────────────────────────────────────
    with st.spinner("Running diagnosis ..."):
        resnet_result = predict_resnet(model, device, img_pil)

        svm_result = None
        if svm_model is not None:
            svm_result = predict_svm(svm_model, img_pil)

        # Grad-CAM
        overlay, heatmap, img_rgb = generate_gradcam_streamlit(
            model, device, img_pil, pred_idx=resnet_result["pred_idx"]
        )

        # Grad-CAM for opposite class (if requested)
        overlay_other = None
        if show_both:
            overlay_other, _, _ = generate_gradcam_streamlit(
                model, device, img_pil,
                pred_idx=1 - resnet_result["pred_idx"]
            )

    # ── Main result banner ─────────────────────────────────────────────────────
    pred_label = resnet_result["label"]
    confidence = resnet_result["confidence"]
    css_class  = "prediction-pneumonia" if pred_label == "PNEUMONIA" else "prediction-normal"
    icon       = "🔴" if pred_label == "PNEUMONIA" else "🟢"

    st.markdown(f"""
<div style='background:#f8f9fa; border-radius:16px; padding:1.5rem; margin:1rem 0;
            border: 2px solid {"#D85A30" if pred_label == "PNEUMONIA" else "#185FA5"}'>
    <h2 style='margin:0; color:{"#D85A30" if pred_label == "PNEUMONIA" else "#185FA5"}'>
        {icon} Diagnosis: {pred_label}
    </h2>
    <p style='margin:0.3rem 0 0; color:#555; font-size:1.05rem;'>
        Confidence: <b>{confidence:.1%}</b>
        &nbsp;|&nbsp; NORMAL: {resnet_result["probabilities"]["NORMAL"]:.1%}
        &nbsp;|&nbsp; PNEUMONIA: {resnet_result["probabilities"]["PNEUMONIA"]:.1%}
    </p>
</div>
""", unsafe_allow_html=True)

    if pred_label == "PNEUMONIA":
        st.markdown("""
<div class='warn-box'>
⚠️ Pneumonia indicators detected. Please consult a qualified radiologist for confirmation.
</div>
""", unsafe_allow_html=True)

    # ── Image panels ──────────────────────────────────────────────────────────
    st.markdown("### 🔬 Visual Explanation (Grad-CAM)")

    if show_both and overlay_other is not None:
        cols = st.columns(4)
        panels = [
            ("Original X-Ray", img_rgb, None),
            (f"Grad-CAM: {pred_label} (predicted)", overlay, None),
            (f"Grad-CAM: {config.CLASSES[1 - resnet_result['pred_idx']]} (contrastive)", overlay_other, None),
            ("Activation Heatmap", heatmap, "jet"),
        ]
    else:
        cols = st.columns(3)
        panels = [
            ("Original X-Ray", img_rgb, None),
            (f"Grad-CAM Overlay\n(focused on: {pred_label})", overlay, None),
            ("Raw Activation Heatmap", heatmap, "jet"),
        ]

    for col, (title, img_data, cmap) in zip(cols, panels):
        with col:
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(img_data, cmap=cmap)
            ax.axis("off")
            ax.set_title(title, fontsize=9, pad=4)
            if cmap == "jet":
                plt.colorbar(plt.cm.ScalarMappable(
                    cmap=plt.cm.jet, norm=plt.Normalize(0, 1)),
                    ax=ax, fraction=0.046, pad=0.04
                )
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

    # ── Grad-CAM interpretation guide ─────────────────────────────────────────
    with st.expander("📖 How to interpret the Grad-CAM heatmap"):
        st.markdown("""
**What Grad-CAM shows:**
- The heatmap highlights which pixel regions the ResNet-50 model found most important for its prediction
- **Red / warm regions** = high activation → model focused here heavily
- **Blue / cool regions** = low activation → model largely ignored these areas

**What to look for:**
- ✅ **Good sign**: Heatmap concentrated on the **lung fields** (central chest area)
- ❌ **Red flag**: Heatmap focusing on image borders, text labels, or equipment artifacts → model may be picking up spurious correlations

**Why this matters:**
In medical AI, it's not enough for a model to be accurate — clinicians need to trust *why* it made a decision.
Grad-CAM makes the model's reasoning transparent and auditable.

**Technical note:**
Gradients flow backward from the predicted class score through the network to `layer4[-1]` (the last convolutional block of ResNet-50).
The spatial average of those gradients weights each of the 2048 feature maps.
The weighted sum is upsampled from 7×7 to 224×224 to match the input image.
        """)

    # ── SVM comparison ────────────────────────────────────────────────────────
    if svm_result is not None:
        st.markdown("---")
        st.markdown("### ⚖️ SVM Baseline Comparison")

        col1, col2 = st.columns(2)
        with col1:
            svm_color = "#D85A30" if svm_result["label"] == "PNEUMONIA" else "#185FA5"
            st.markdown(f"""
<div class='metric-card'>
    <div class='metric-label'>SVM + HOG</div>
    <div class='metric-value' style='color:{svm_color}'>{svm_result["label"]}</div>
    <div class='metric-label'>Confidence: {svm_result["confidence"]:.1%}</div>
</div>
""", unsafe_allow_html=True)
        with col2:
            rnet_color = "#D85A30" if resnet_result["label"] == "PNEUMONIA" else "#185FA5"
            st.markdown(f"""
<div class='metric-card'>
    <div class='metric-label'>ResNet-50 (DL)</div>
    <div class='metric-value' style='color:{rnet_color}'>{resnet_result["label"]}</div>
    <div class='metric-label'>Confidence: {resnet_result["confidence"]:.1%}</div>
</div>
""", unsafe_allow_html=True)

        if svm_result["label"] != resnet_result["label"]:
            st.warning("⚠️ The two models disagree on this image. ResNet-50 is more reliable (93.6% vs 75.3% test accuracy).")
        else:
            st.success("✅ Both models agree on the prediction.")


# ─── Tab 2: Metrics Dashboard ─────────────────────────────────────────────────

def render_metrics_tab():
    st.markdown("### 📊 Model Performance Comparison")
    st.markdown("Results on the held-out test set (624 images, never seen during training).")

    # ── Metric cards ──────────────────────────────────────────────────────────
    metrics = {
        "ResNet-50": {
            "Accuracy":  0.9359, "Precision": 0.9353,
            "Recall":    0.9641, "F1 Score":  0.9495,
            "AUC-ROC":   0.9805,
        },
        "SVM + HOG": {
            "Accuracy":  0.7532, "Precision": 0.7200,
            "Recall":    0.9900, "F1 Score":  0.7200,
            "AUC-ROC":   None,
        },
    }

    col1, col2, col3, col4, col5 = st.columns(5)
    cols = [col1, col2, col3, col4, col5]
    for col, metric_name in zip(cols, ["Accuracy", "Precision", "Recall", "F1 Score", "AUC-ROC"]):
        resnet_val = metrics["ResNet-50"][metric_name]
        svm_val    = metrics["SVM + HOG"][metric_name]
        col.metric(
            label=metric_name,
            value=f"{resnet_val:.4f}",
            delta=f"+{resnet_val - svm_val:.4f} vs SVM" if svm_val else "ResNet only",
        )

    st.markdown("---")

    # ── Comparison bar chart ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    metric_names  = ["Accuracy", "Precision", "Recall", "F1 Score"]
    resnet_values = [metrics["ResNet-50"][m] for m in metric_names]
    svm_values    = [metrics["SVM + HOG"][m] for m in metric_names]

    x = np.arange(len(metric_names))
    w = 0.35
    bars1 = ax.bar(x - w/2, resnet_values, w, label="ResNet-50", color="#185FA5", alpha=0.85)
    bars2 = ax.bar(x + w/2, svm_values,    w, label="SVM + HOG", color="#D85A30", alpha=0.85)

    ax.set_ylim(0, 1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylabel("Score")
    ax.set_title("ResNet-50 vs SVM — Test Set Metrics", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # ── Saved plots ────────────────────────────────────────────────────────────
    st.markdown("### 📈 Training Curves & Evaluation Plots")
    plot_files = {
        "Learning Curves":         config.PLOTS_DIR / "learning_curves.png",
        "Confusion Matrix":        config.PLOTS_DIR / "confusion_matrix_resnet-50.png",
        "ROC Curve":               config.PLOTS_DIR / "roc_curve_comparison.png",
        "EDA: Class Distribution": config.PLOTS_DIR / "eda_class_distribution.png",
        "EDA: Sample Images":      config.PLOTS_DIR / "eda_sample_images.png",
    }

    available = {name: path for name, path in plot_files.items() if path.exists()}

    if not available:
        st.info("Run `python train.py --model resnet` and `python evaluate.py` first to generate plots.")
    else:
        selected = st.selectbox("Select plot", list(available.keys()))
        st.image(str(available[selected]), use_column_width=True)

    # ── Key insight callout ───────────────────────────────────────────────────
    st.markdown("""
<div class='info-box'>
🔑 <b>Why Recall matters most in medical AI:</b><br>
Recall (sensitivity) = out of all actual Pneumonia cases, how many did the model catch?<br>
A <b>False Negative</b> (missed pneumonia) means a sick patient is told they're fine —
clinically dangerous. Our ResNet-50 achieves <b>96.4% recall</b>, missing very few true cases.
</div>
""", unsafe_allow_html=True)


# ─── Tab 3: About ─────────────────────────────────────────────────────────────

def render_about_tab():
    st.markdown("""
### 🏗️ Project Architecture

**Pipeline overview:**

```
Chest X-Ray Image (5,856 images)
    ↓
Data Pipeline
    ├── Augmentation (train): RandomCrop, HFlip, Rotation, ColorJitter
    └── Normalization: ImageNet mean/std

    ↓
Model Pipeline
    ├── SVM Baseline: HOG features (24,336-dim) → StandardScaler → SVM (RBF)
    └── ResNet-50 (Transfer Learning):
            ├── Frozen: layer1, layer2, layer3 (ImageNet features)
            ├── Fine-tuned: layer4 (chest X-ray adaptation)
            └── Custom head: Dropout → FC(2048→256) → ReLU → Dropout → FC(256→2)

    ↓
Explainability (Grad-CAM)
    ├── Hook layer4[-1] for forward activations + backward gradients
    ├── Global average pool gradients → channel weights
    ├── Weighted sum of feature maps → ReLU → upsample 7×7 → 224×224
    └── Heatmap overlay on original X-ray
```

### 📚 Dataset
- **Name**: Chest X-Ray Images (Pneumonia) — Kaggle
- **Size**: 5,856 images (train: 5,216 | val: 16 | test: 624)
- **Classes**: NORMAL (1,341 train) vs PNEUMONIA (3,875 train)
- **Imbalance handling**: Weighted CrossEntropyLoss (NORMAL weight: 1.94×)

### 🧠 Model Details
- **Backbone**: ResNet-50 (He et al., 2016) — pretrained on ImageNet
- **Fine-tuned layers**: `layer4` (last residual block) + custom classification head
- **Trainable params**: 15,489,794 / 24,033,090 (64.5%)
- **Training**: 20 epochs, Adam optimizer (lr=1e-4), StepLR scheduler

### 🔍 Explainability
- **Method**: Grad-CAM (Selvaraju et al., 2017)
- **Target layer**: `layer4[-1]` — highest semantic features
- **Output**: 7×7 activation map upsampled to 224×224 and blended on input

### 📖 References
1. He et al., "Deep Residual Learning for Image Recognition" (CVPR 2016)
2. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks" (ICCV 2017)
3. Rajpurkar et al., "CheXNet: Radiologist-Level Pneumonia Detection" (2017)
4. Kaggle Chest X-Ray dataset — Paul Mooney
    """)


# ─── Main app ─────────────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown('<p class="main-header">🫁 Medical X-Ray Diagnosis</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Explainable AI with ResNet-50 + Grad-CAM | VIT Pune — Deep Learning Course Project</p>',
                unsafe_allow_html=True)

    # Sidebar settings (stored in session state for access in tabs)
    alpha, colormap, show_both = render_sidebar()
    st.session_state["sidebar_settings"] = (alpha, colormap, show_both)

    # Load models
    model, device = load_resnet()
    svm_model     = load_svm()

    if model is None:
        st.error("❌ ResNet-50 checkpoint not found. Run `python train.py --model resnet` first.")
        st.stop()

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔬 Diagnosis & Grad-CAM", "📊 Metrics Dashboard", "📖 About"])

    with tab1:
        render_diagnosis_tab(model, device, svm_model)

    with tab2:
        render_metrics_tab()

    with tab3:
        render_about_tab()


if __name__ == "__main__":
    main()
