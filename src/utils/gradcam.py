"""
src/utils/gradcam.py
--------------------
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation.

What it does:
    Given a trained CNN and an input image, Grad-CAM produces a heatmap
    showing WHICH pixels the model paid attention to when making its prediction.

How it works (3 steps):
    1. Forward pass → get prediction + keep layer4 feature maps (7×7×2048)
    2. Backward pass → compute gradients of predicted class score
       w.r.t. each feature map channel
    3. Global average pool the gradients → importance weight per channel
       Weighted sum of feature maps → ReLU → upsample to 224×224

Why layer4?
    layer4 is the last convolutional block. It has the highest-level semantic
    features — it 'knows' about lung patterns, not just edges.
    Earlier layers have more spatial detail but less semantic meaning.

Output: A colored heatmap overlaid on the original X-ray.
    Red   = model looked here most (high activation)
    Blue  = model ignored this region
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from src.data.dataset import get_eval_transforms
from configs.config import CLASSES, IMG_MEAN, IMG_STD, PLOTS_DIR


# ─── Core Grad-CAM ────────────────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM using PyTorch hooks — no external library needed.

    Hooks let us intercept:
      - forward_hook  : captures the feature maps output by layer4
      - backward_hook : captures the gradients flowing INTO layer4

    Usage:
        cam = GradCAM(model, target_layer=model.layer4[-1])
        heatmap, pred, conf = cam(image_tensor, class_idx=None)
        # class_idx=None → use predicted class (default)
        # class_idx=1    → force Grad-CAM for PNEUMONIA class
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None   # Will hold grads after backward
        self.activations  = None   # Will hold feature maps after forward

        # Register hooks
        self._fwd_hook = target_layer.register_forward_hook(self._save_activations)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        """Forward hook: save layer4 output (B, 2048, 7, 7)."""
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        """Backward hook: save gradients of loss w.r.t. layer4 output."""
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor: torch.Tensor,
                 class_idx: int = None) -> tuple:
        """
        Generate Grad-CAM heatmap for input_tensor.

        Args:
            input_tensor : Tensor (1, 3, 224, 224) — preprocessed image
            class_idx    : Target class index. None = use argmax prediction.

        Returns:
            heatmap  : np.ndarray (224, 224) in [0, 1] — raw CAM
            pred_idx : int — predicted class index
            confidence : float — softmax confidence of predicted class
        """
        self.model.eval()

        # ── Forward pass ──────────────────────────────────────────────────────
        logits = self.model(input_tensor)                      # (1, 2)
        probs  = torch.softmax(logits, dim=1)[0]               # (2,)
        pred_idx   = logits.argmax(dim=1).item()
        confidence = probs[pred_idx].item()

        # Determine which class to visualise
        target_class = class_idx if class_idx is not None else pred_idx

        # ── Backward pass ─────────────────────────────────────────────────────
        self.model.zero_grad()
        # Create a one-hot vector to select only the target class score
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1.0
        logits.backward(gradient=one_hot, retain_graph=False)

        # ── Compute CAM ───────────────────────────────────────────────────────
        # gradients  : (1, 2048, 7, 7)
        # activations: (1, 2048, 7, 7)
        grads = self.gradients[0]          # (2048, 7, 7)
        acts  = self.activations[0]        # (2048, 7, 7)

        # Global average pool over spatial dims → importance weight per channel
        weights = grads.mean(dim=(1, 2))   # (2048,)

        # Weighted combination of forward activation maps
        cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=acts.device)  # (7, 7)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        # ReLU: only keep regions that positively contributed to prediction
        cam = F.relu(cam)

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)

        # Upsample from 7×7 to 224×224
        heatmap = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),   # (1, 1, 7, 7)
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        ).squeeze().cpu().numpy()                   # (224, 224)

        return heatmap, pred_idx, confidence

    def remove_hooks(self):
        """Call when done to avoid memory leaks."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ─── Overlay helpers ──────────────────────────────────────────────────────────

def heatmap_to_overlay(original_img_rgb: np.ndarray,
                       heatmap: np.ndarray,
                       colormap: int = cv2.COLORMAP_JET,
                       alpha: float = 0.45) -> np.ndarray:
    """
    Blend a Grad-CAM heatmap onto the original RGB image.

    Args:
        original_img_rgb : H×W×3 uint8 array (RGB)
        heatmap          : H×W float array in [0, 1]
        colormap         : OpenCV colormap constant (JET = red/blue heatmap)
        alpha            : Heatmap opacity (0 = invisible, 1 = fully opaque)

    Returns:
        overlay : H×W×3 uint8 array (RGB) — blended image
    """
    # Convert heatmap to uint8 BGR colormap
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_bgr   = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_rgb   = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Resize heatmap to match original image size (in case it differs)
    h, w = original_img_rgb.shape[:2]
    if heatmap_rgb.shape[:2] != (h, w):
        heatmap_rgb = cv2.resize(heatmap_rgb, (w, h))

    # Weighted blend
    overlay = cv2.addWeighted(
        original_img_rgb.astype(np.float32), 1 - alpha,
        heatmap_rgb.astype(np.float32),      alpha,
        0
    ).astype(np.uint8)

    return overlay


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a normalised image tensor back to a displayable uint8 RGB array.

    Args:
        tensor : (3, H, W) float tensor normalised with ImageNet mean/std

    Returns:
        img : (H, W, 3) uint8 RGB numpy array in [0, 255]
    """
    mean = np.array(IMG_MEAN)
    std  = np.array(IMG_STD)

    img = tensor.permute(1, 2, 0).numpy()     # (H, W, 3)
    img = img * std + mean                     # Undo normalisation
    img = np.clip(img, 0, 1)
    img = (img * 255).astype(np.uint8)
    return img


# ─── Full pipeline: image → heatmap → figure ─────────────────────────────────

def run_gradcam(model: torch.nn.Module,
                image_path: Path,
                device: torch.device,
                class_idx: int = None,
                save: bool = True,
                show_both_classes: bool = False) -> dict:
    """
    Full Grad-CAM pipeline for a single image.

    Args:
        model            : Trained XRayResNet model
        image_path       : Path to input chest X-ray
        device           : torch.device
        class_idx        : None = predicted class; 0 = NORMAL; 1 = PNEUMONIA
        save             : Save output figure to outputs/plots/
        show_both_classes: Generate Grad-CAM for both classes side by side

    Returns:
        dict with 'heatmap', 'overlay', 'pred_class', 'confidence',
                  'probabilities', 'figure_path' (if saved)
    """
    # ── Load and preprocess image ──────────────────────────────────────────────
    img_pil     = Image.open(image_path).convert("RGB")
    img_resized = img_pil.resize((224, 224))
    img_rgb     = np.array(img_resized)               # (224, 224, 3) uint8

    transform   = get_eval_transforms()
    img_tensor  = transform(img_resized).unsqueeze(0).to(device)   # (1, 3, 224, 224)
    img_tensor.requires_grad_(True)

    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    cam_module = GradCAM(model, target_layer=model.layer4[-1])

    heatmap, pred_idx, confidence = cam_module(img_tensor, class_idx=class_idx)
    overlay = heatmap_to_overlay(img_rgb, heatmap)

    # Probabilities for both classes
    with torch.no_grad():
        logits = model(img_tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    cam_module.remove_hooks()

    # ── Build figure ──────────────────────────────────────────────────────────
    if show_both_classes:
        # Generate Grad-CAM for the other class too
        cam_module2 = GradCAM(model, target_layer=model.layer4[-1])
        other_class = 1 - pred_idx
        heatmap2, _, _ = cam_module2(
            transform(img_resized).unsqueeze(0).to(device).requires_grad_(True),
            class_idx=other_class
        )
        overlay2 = heatmap_to_overlay(img_rgb, heatmap2)
        cam_module2.remove_hooks()

        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        titles = [
            "Original X-Ray",
            f"Grad-CAM: {CLASSES[pred_idx]}\n(predicted, conf={confidence:.1%})",
            f"Grad-CAM: {CLASSES[other_class]}\n(contrastive view)",
            "Heatmap only",
        ]
        images_to_show = [img_rgb, overlay, overlay2, heatmap]
        cmaps = [None, None, None, "jet"]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        titles = [
            "Original X-Ray",
            f"Grad-CAM Overlay\n(focused on {CLASSES[pred_idx]})",
            "Activation Heatmap",
        ]
        images_to_show = [img_rgb, overlay, heatmap]
        cmaps = [None, None, "jet"]

    pred_str = CLASSES[pred_idx]
    title_color = "#D85A30" if pred_idx == 1 else "#185FA5"
    fig.suptitle(
        f"Prediction: {pred_str}  |  Confidence: {confidence:.1%}  "
        f"|  NORMAL: {probs[0]:.1%}  |  PNEUMONIA: {probs[1]:.1%}",
        fontsize=12, fontweight="bold", color=title_color
    )

    for ax, img, title, cmap in zip(axes, images_to_show, titles, cmaps):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    # Add colorbar for heatmap
    sm = plt.cm.ScalarMappable(cmap=plt.cm.jet,
                                norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    plt.colorbar(sm, ax=axes[-1], fraction=0.046, pad=0.04,
                 label="Activation intensity")

    plt.tight_layout()

    figure_path = None
    if save:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        figure_path = PLOTS_DIR / f"gradcam_{stem}.png"
        fig.savefig(figure_path, bbox_inches="tight", dpi=150)
        print(f"  Grad-CAM saved → {figure_path}")

    plt.close()

    return {
        "heatmap":       heatmap,
        "overlay":       overlay,
        "original":      img_rgb,
        "pred_class":    pred_str,
        "pred_idx":      pred_idx,
        "confidence":    confidence,
        "probabilities": {cls: float(p) for cls, p in zip(CLASSES, probs)},
        "figure_path":   figure_path,
    }


# ─── Batch: generate Grad-CAM for sample images ───────────────────────────────

def generate_gradcam_samples(model: torch.nn.Module,
                             device: torch.device,
                             n_per_class: int = 3):
    """
    Generate Grad-CAM visualisations for n_per_class images from each class.
    Useful for the report — shows the model attends to the right lung regions.
    """
    from configs.config import KAGGLE_TEST_DIR

    print(f"\nGenerating Grad-CAM samples ({n_per_class} per class) ...")

    for cls in CLASSES:
        cls_dir = KAGGLE_TEST_DIR / cls
        images  = sorted(cls_dir.glob("*.jpeg"))[:n_per_class]

        for img_path in images:
            result = run_gradcam(model, img_path, device,
                                 save=True, show_both_classes=False)
            print(f"  [{cls}] {img_path.name} → {result['pred_class']} "
                  f"({result['confidence']:.1%})")

    print(f"\nAll Grad-CAM samples saved to {PLOTS_DIR}")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from src.models.resnet_model import build_model
    from configs.config import CHECKPOINT_DIR, KAGGLE_TEST_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single image. If None, runs batch samples.")
    parser.add_argument("--checkpoint", type=str,
                        default=str(CHECKPOINT_DIR / "best_model.pth"))
    parser.add_argument("--n-samples", type=int, default=3)
    args = parser.parse_args()

    model, device = build_model()
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Model loaded from {args.checkpoint}")

    if args.image:
        result = run_gradcam(model, Path(args.image), device,
                             save=True, show_both_classes=True)
        print(f"\nPrediction : {result['pred_class']}")
        print(f"Confidence : {result['confidence']:.2%}")
    else:
        generate_gradcam_samples(model, device, n_per_class=args.n_samples)
