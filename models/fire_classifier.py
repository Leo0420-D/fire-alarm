"""
ConvNeXt-Tiny fire classifier with a 4-class head.
This is the "视觉大模型" core — distinguishes dangerous lab fires from
safe equipment flames (Bunsen burners, hot plates, etc.).
"""
import os
import timm
import torch
import torch.nn as nn

from config.settings import (
    CLASSIFIER_NAME,
    CLASSIFIER_NUM_CLASSES,
    CLASSIFIER_DROPOUT,
    CLASSIFIER_WEIGHTS,
    DEVICE,
    CLASS_NAMES,
    CHECKPOINT_DIR,
)
from utils.logging_config import logger


class FireClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = CLASSIFIER_NAME,
        num_classes: int = CLASSIFIER_NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = CLASSIFIER_DROPOUT,
        local_weights_dir: str = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        # Determine pretrained source
        pretrained_cfg = False
        local_backbone_weights = None

        if pretrained:
            local_backbone_weights = self._find_local_weights(model_name, local_weights_dir)
            if local_backbone_weights:
                logger.info(f"Found local weights: {local_backbone_weights}")
            else:
                pretrained_cfg = CLASSIFIER_WEIGHTS

        self.backbone = timm.create_model(
            model_name, pretrained=pretrained_cfg, num_classes=0
        )
        self.num_features = self.backbone.num_features

        # Load local weights into backbone (bypasses HF download)
        if local_backbone_weights:
            state = torch.load(local_backbone_weights, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(state, strict=False)
            logger.info(f"Loaded backbone weights from local file.")

        self.head = nn.Sequential(
            nn.LayerNorm(self.num_features),
            nn.Dropout(dropout),
            nn.Linear(self.num_features, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )
        self._init_head()

    def _find_local_weights(self, model_name: str, local_dir: str = None) -> str | None:
        """Find local weight files. Returns path or None."""
        candidates = []

        if local_dir and os.path.isfile(local_dir):
            candidates.append(local_dir)
        elif local_dir and os.path.isdir(local_dir):
            candidates.extend([
                os.path.join(local_dir, f"{model_name}.pth"),
                os.path.join(local_dir, f"{model_name}.pt"),
            ])

        candidates.extend([
            str(CHECKPOINT_DIR / "convnext_tiny_22k_1k_384.pth"),
            str(CHECKPOINT_DIR / f"{model_name}.pth"),
            str(CHECKPOINT_DIR / f"{model_name}.pt"),
        ])

        for path in candidates:
            if os.path.isfile(path):
                return path
        return None

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        features = self.backbone(x)       # (B, num_features)
        logits = self.head(features)      # (B, num_classes)
        return logits

    def predict(self, x):
        """Return predicted class indices."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return logits.argmax(dim=1)

    def predict_proba(self, x):
        """Return softmax probabilities."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return logits.softmax(dim=1)

    def to_device(self):
        self.to(DEVICE)
        return self


def build_classifier(weights_path: str = None) -> FireClassifier:
    """Factory: build classifier, optionally loading fine-tuned weights (full model state_dict)."""
    model = FireClassifier(
        local_weights_dir=weights_path  # used as backbone pretrained source
    ).to_device()
    # If weights_path is our own fine-tuned checkpoint (contains 'head.' keys),
    # load it over the whole model
    if weights_path and os.path.isfile(weights_path):
        state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
        if any(k.startswith("head.") for k in state.keys()):
            model.load_state_dict(state)
            logger.info(f"Loaded fine-tuned classifier from {weights_path}")
    return model


def get_class_names() -> list:
    return CLASS_NAMES
