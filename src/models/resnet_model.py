"""
src/models/resnet_model.py
--------------------------
ResNet-50 fine-tuned for binary chest X-ray classification.

Strategy:
  1. Load ImageNet pre-trained ResNet-50
  2. Freeze all layers (we keep the learned feature detector)
  3. Unfreeze layer4 (last residual block) for domain adaptation
  4. Replace the final FC layer with our classification head

Why ResNet-50?
  - Strong ImageNet features transfer well to medical images
  - Deep enough to capture subtle pneumonia patterns
  - Small enough to train on a laptop GPU in under 2 hours
  - Widely used benchmark (easy to compare your results)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.nn as nn
from torchvision import models
from configs.config import (
    NUM_CLASSES, DROPOUT_RATE, PRETRAINED,
    UNFREEZE_LAYER4, BACKBONE
)


class XRayResNet(nn.Module):
    """
    ResNet-50 with a custom classification head for binary X-ray diagnosis.

    Architecture:
        ResNet-50 backbone (ImageNet pre-trained)
            └── Layer 1-3  : Frozen — act as a feature extractor
            └── Layer 4    : Unfrozen — fine-tuned for chest X-ray patterns
            └── AvgPool    : Global average pooling → 2048-dim vector
        Custom head:
            └── Dropout(0.5)
            └── Linear(2048 → 256)
            └── ReLU
            └── Dropout(0.3)
            └── Linear(256 → 2)   ← NORMAL vs PNEUMONIA

    Grad-CAM note:
        We expose self.target_layer pointing to layer4's last block.
        This is the layer Grad-CAM hooks into for heatmap generation.
    """

    def __init__(self):
        super(XRayResNet, self).__init__()

        # ── Load backbone ─────────────────────────────────────────────────────
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if PRETRAINED else None
        backbone = models.resnet50(weights=weights)

        # ── Freeze all parameters ─────────────────────────────────────────────
        for param in backbone.parameters():
            param.requires_grad = False

        # ── Selectively unfreeze layer4 ───────────────────────────────────────
        if UNFREEZE_LAYER4:
            for param in backbone.layer4.parameters():
                param.requires_grad = True

        # ── Extract backbone layers (everything except the final FC) ──────────
        self.conv1   = backbone.conv1
        self.bn1     = backbone.bn1
        self.relu    = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1  = backbone.layer1
        self.layer2  = backbone.layer2
        self.layer3  = backbone.layer3
        self.layer4  = backbone.layer4     # ← Grad-CAM hooks here
        self.avgpool = backbone.avgpool

        # ── Custom classification head ────────────────────────────────────────
        in_features = backbone.fc.in_features   # 2048 for ResNet-50
        self.classifier = nn.Sequential(
            nn.Dropout(p=DROPOUT_RATE),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, NUM_CLASSES),
        )

        # ── Expose target layer for Grad-CAM ─────────────────────────────────
        self.target_layer = [self.layer4[-1]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x : Tensor of shape (B, 3, 224, 224)

        Returns:
            logits : Tensor of shape (B, NUM_CLASSES)
                     Raw scores — pass through softmax for probabilities.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)      # (B, 2048, 7, 7) — spatial feature maps

        x = self.avgpool(x)     # (B, 2048, 1, 1)
        x = torch.flatten(x, 1) # (B, 2048)

        x = self.classifier(x)  # (B, NUM_CLASSES)
        return x

    def get_trainable_params(self) -> dict:
        """Return count of trainable vs frozen parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        return {
            "trainable": trainable,
            "frozen":    total - trainable,
            "total":     total,
            "pct_trainable": 100 * trainable / total,
        }


def build_model(device: torch.device = None) -> XRayResNet:
    """
    Convenience function — creates model and moves to device.

    Args:
        device : torch.device. If None, auto-detects GPU/MPS/CPU.

    Returns:
        XRayResNet model on the correct device.
    """
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")   # Apple Silicon
        else:
            device = torch.device("cpu")

    model = XRayResNet().to(device)

    info = model.get_trainable_params()
    print(f"\nModel: ResNet-50 (fine-tuned)")
    print(f"  Device          : {device}")
    print(f"  Total params    : {info['total']:,}")
    print(f"  Trainable       : {info['trainable']:,} ({info['pct_trainable']:.1f}%)")
    print(f"  Frozen          : {info['frozen']:,}")
    print(f"  Target layer    : layer4[-1]  (for Grad-CAM)")

    return model, device


# ─── Sanity check ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model, device = build_model()

    # Fake batch to verify shapes
    dummy = torch.randn(4, 3, 224, 224).to(device)
    out   = model(dummy)

    print(f"\nForward pass check")
    print(f"  Input  : {dummy.shape}")   # torch.Size([4, 3, 224, 224])
    print(f"  Output : {out.shape}")     # torch.Size([4, 2])
    print("  ✓ Model architecture OK")