"""
Offline evaluation on a held-out test set.
"""
import argparse
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

from config.settings import CLASSIFIER_IMG_SIZE, DEVICE, CLASS_NAMES
from data.dataset.fire_dataset import FireClassificationDataset
from data.dataset.transforms import get_classification_transforms
from models.fire_classifier import FireClassifier
from training.metrics import compute_metrics, compute_fire_safety_metrics
from utils.logging_config import logger


@torch.no_grad()
def evaluate(weights_path: str, test_dir: str, batch_size: int = 16):
    logger.info(f"Loading model from {weights_path}")
    model = FireClassifier()
    state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    transform = get_classification_transforms(CLASSIFIER_IMG_SIZE, is_train=False)
    dataset = FireClassificationDataset(test_dir, transform=lambda img: transform(image=img)["image"])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    logger.info(f"Test samples: {len(dataset)}")

    all_logits = []
    all_targets = []

    for images, targets in loader:
        images = images.to(DEVICE)
        logits = model(images)
        all_logits.append(logits.cpu())
        all_targets.append(targets)

    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)

    metrics = compute_metrics(all_logits, all_targets, CLASS_NAMES)
    safety = compute_fire_safety_metrics(all_logits, all_targets)

    logger.info(f"\n{'='*50}")
    logger.info(f"Overall Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"ROC-AUC (macro): {metrics['roc_auc_macro']:.4f}")
    logger.info(f"\n--- Safety Metrics ---")
    logger.info(f"TPR (Danger Recall): {safety['true_positive_rate']:.4f}")
    logger.info(f"FPR (False Alarm):    {safety['false_positive_rate']:.4f}")
    logger.info(f"FNR (Miss Rate):      {safety['false_negative_rate']:.4f}")
    logger.info(f"TP: {safety['tp']}, FP: {safety['fp']}, FN: {safety['fn']}, TN: {safety['tn']}")

    logger.info(f"\n--- Per-Class Report ---")
    for cls_name, cls_metrics in metrics["per_class"].items():
        logger.info(
            f"  {cls_name:25s} | P={cls_metrics['precision']:.4f} "
            f"R={cls_metrics['recall']:.4f} F1={cls_metrics['f1']:.4f} "
            f"N={int(cls_metrics['support'])}"
        )

    logger.info(f"\n--- Confusion Matrix ---")
    logger.info(f"\n{metrics['confusion_matrix']}")

    return metrics, safety


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--test_dir", type=str, default="data/processed/classify/val")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    evaluate(args.weights, args.test_dir, args.batch_size)
