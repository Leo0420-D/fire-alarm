"""
Custom metrics for fire detection evaluation.
"""
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)


def compute_metrics(logits: torch.Tensor, targets: torch.Tensor, class_names: list = None):
    """
    Compute per-class accuracy, precision, recall, F1, and overall metrics.

    Returns:
        dict with keys: accuracy, per_class_precision, per_class_recall,
                        per_class_f1, confusion_matrix, roc_auc (macro)
    """
    probs = logits.softmax(dim=1).cpu().numpy()
    preds = logits.argmax(dim=1).cpu().numpy()
    targets_np = targets.cpu().numpy()

    precision, recall, f1, support = precision_recall_fscore_support(
        targets_np, preds, average=None, zero_division=0
    )
    acc = accuracy_score(targets_np, preds)

    # ROC-AUC (one-vs-rest, macro average)
    try:
        roc_auc = roc_auc_score(targets_np, probs, multi_class="ovr", average="macro")
    except ValueError:
        roc_auc = 0.0

    cm = confusion_matrix(targets_np, preds)

    metrics = {
        "accuracy": acc,
        "roc_auc_macro": roc_auc,
        "confusion_matrix": cm,
        "per_class": {},
    }

    names = class_names or [f"class_{i}" for i in range(len(precision))]
    for i, name in enumerate(names):
        metrics["per_class"][name] = {
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": support[i],
        }

    return metrics


def compute_fire_safety_metrics(logits: torch.Tensor, targets: torch.Tensor):
    """
    Critical safety metrics specifically for fire detection:
    - False Positive Rate (alarm fatigue prevention)
    - False Negative Rate for dangerous_fire (safety-critical)

    Assumes class index 0 = dangerous_fire.
    """
    preds = logits.argmax(dim=1).cpu().numpy()
    targets_np = targets.cpu().numpy()

    # dangerous_fire is class 0
    danger_mask = targets_np == 0
    safe_mask = targets_np != 0

    tp = ((preds == 0) & danger_mask).sum()
    fn = ((preds != 0) & danger_mask).sum()
    fp = ((preds == 0) & safe_mask).sum()
    tn = ((preds != 0) & safe_mask).sum()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # recall (should be >0.99)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # false alarm rate (should be <0.02)
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # miss rate (should be <0.01)

    return {
        "true_positive_rate": tpr,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }
