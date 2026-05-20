"""
Loss functions for fire classification.
Focal Loss handles the extreme class imbalance of fire vs. normal scenes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.settings import CLASS_LOSS_WEIGHTS


class FocalLoss(nn.Module):
    """
    Focal Loss for imbalanced classification.
    Down-weights easy examples (normal lab scenes) and focuses on hard ones
    (the dangerous_fire vs. safe_lab_equipment boundary).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha: list = None, gamma: float = 2.0):
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        else:
            self.register_buffer("alpha", torch.tensor(CLASS_LOSS_WEIGHTS, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        p_t = torch.exp(-ce_loss)
        focal_loss = self.alpha[targets] * (1 - p_t) ** self.gamma * ce_loss
        return focal_loss.mean()


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy with label smoothing for regularization."""

    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(1)
        with torch.no_grad():
            smooth_targets = torch.zeros_like(logits)
            smooth_targets.fill_(self.smoothing / (n_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        log_probs = F.log_softmax(logits, dim=1)
        return -(smooth_targets * log_probs).sum(dim=1).mean()
