"""
predict.py
----------
Run inference on a single chest X-ray image.
Prints prediction + confidence. Grad-CAM overlay coming in next phase.

Usage:
    python predict.py --image path/to/xray.jpg
    python predict.py --image path/to/xray.jpg --checkpoint outputs/checkpoints/best_model.pth
"""

import sys
import argparse
import torch
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from configs import config
from src.models.resnet_model import build_model
from src.data.dataset import get_eval_transforms


def predict_single(image_path: Path, checkpoint_path: Path) -> dict:
    """
    Predict Normal/Pneumonia for a single image.

    Returns:
        dict with 'label', 'class_name', 'confidence', 'probabilities'
    """
    # ── Load model ────────────────────────────────────────────────────────────
    model, device = build_model()
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # ── Preprocess image ──────────────────────────────────────────────────────
    transform = get_eval_transforms()
    img_pil   = Image.open(image_path).convert("RGB")
    img_tensor = transform(img_pil).unsqueeze(0).to(device)   # (1, 3, 224, 224)

    # ── Inference ─────────────────────────────────────────────────────────────
    with torch.no_grad():
        outputs = model(img_tensor)                            # (1, 2)
        probs   = torch.softmax(outputs, dim=1)[0]            # (2,)
        label   = probs.argmax().item()
        confidence = probs[label].item()

    result = {
        "label":      label,
        "class_name": config.CLASSES[label],
        "confidence": confidence,
        "probabilities": {
            cls: prob.item()
            for cls, prob in zip(config.CLASSES, probs)
        },
    }

    # ── Display ───────────────────────────────────────────────────────────────
    print(f"\n{'─' * 40}")
    print(f"  Image      : {image_path.name}")
    print(f"  Prediction : {result['class_name']}")
    print(f"  Confidence : {result['confidence']:.2%}")
    print(f"  NORMAL     : {result['probabilities']['NORMAL']:.2%}")
    print(f"  PNEUMONIA  : {result['probabilities']['PNEUMONIA']:.2%}")
    print(f"{'─' * 40}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Single X-Ray Prediction")
    parser.add_argument("--image",      type=str, required=True)
    parser.add_argument("--checkpoint", type=str,
                        default=str(config.CHECKPOINT_DIR / "best_model.pth"))
    args = parser.parse_args()

    predict_single(
        image_path=Path(args.image),
        checkpoint_path=Path(args.checkpoint),
    )