"""
Training loop for the ConvNeXt fire classifier.
Features: mixed precision, cosine annealing with warmup, early stopping,
Focal Loss for class imbalance, TensorBoard logging.
"""
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config.settings import (
    CLASSIFIER_IMG_SIZE,
    CLASSIFIER_BATCH_SIZE,
    CLASSIFIER_LR,
    CLASSIFIER_WEIGHT_DECAY,
    CLASSIFIER_EPOCHS,
    CLASSIFIER_WARMUP_EPOCHS,
    CLASSIFIER_EARLY_STOP_PATIENCE,
    CLASSIFIER_GRAD_ACCUM,
    DEVICE,
    USE_AMP,
    CHECKPOINT_DIR,
    LOGS_DIR,
)
from data.dataset.fire_dataset import FireClassificationDataset
from data.dataset.transforms import get_classification_transforms
from models.fire_classifier import FireClassifier
from training.losses import FocalLoss
from training.metrics import compute_metrics, compute_fire_safety_metrics
from utils.logging_config import logger


def train_one_epoch(model, loader, optimizer, criterion, scaler, epoch):
    model.train()
    running_loss = 0.0
    all_logits = []
    all_targets = []

    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]")
    for step, (images, targets) in enumerate(pbar):
        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        with torch.autocast(DEVICE, enabled=USE_AMP):
            logits = model(images)
            loss = criterion(logits, targets) / CLASSIFIER_GRAD_ACCUM

        scaler.scale(loss).backward()

        if (step + 1) % CLASSIFIER_GRAD_ACCUM == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        running_loss += loss.item() * CLASSIFIER_GRAD_ACCUM
        all_logits.append(logits.detach().cpu())
        all_targets.append(targets.detach().cpu())

        pbar.set_postfix({"loss": f"{loss.item() * CLASSIFIER_GRAD_ACCUM:.4f}"})

    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    metrics = compute_metrics(all_logits, all_targets)

    return running_loss / len(loader), metrics


@torch.no_grad()
def validate(model, loader, criterion, epoch):
    model.eval()
    running_loss = 0.0
    all_logits = []
    all_targets = []

    pbar = tqdm(loader, desc=f"Epoch {epoch} [val]")
    for images, targets in pbar:
        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        logits = model(images)
        loss = criterion(logits, targets)

        running_loss += loss.item()
        all_logits.append(logits.cpu())
        all_targets.append(targets.cpu())

    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    metrics = compute_metrics(all_logits, all_targets)
    safety = compute_fire_safety_metrics(all_logits, all_targets)

    return running_loss / len(loader), metrics, safety


def train(
    train_dir: str,
    val_dir: str,
    epochs: int = CLASSIFIER_EPOCHS,
    batch_size: int = CLASSIFIER_BATCH_SIZE,
    lr: float = CLASSIFIER_LR,
    resume_from: str = None,
):
    logger.info("Building data loaders...")
    train_transform = get_classification_transforms(CLASSIFIER_IMG_SIZE, is_train=True)
    val_transform = get_classification_transforms(CLASSIFIER_IMG_SIZE, is_train=False)

    train_dataset = FireClassificationDataset(train_dir, transform=lambda img: train_transform(image=img)["image"])
    val_dataset = FireClassificationDataset(val_dir, transform=lambda img: val_transform(image=img)["image"])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )

    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    logger.info(f"Classes: {train_dataset.num_classes}")

    logger.info("Building model...")
    model = FireClassifier()
    if resume_from:
        logger.info(f"Resuming from {resume_from}")
        state = torch.load(resume_from, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
    model.to(DEVICE)

    criterion = FocalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CLASSIFIER_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2,
    )
    scaler = torch.amp.GradScaler(DEVICE, enabled=USE_AMP)

    writer = SummaryWriter(LOGS_DIR / "classifier")

    best_val_f1 = 0.0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        # Warmup
        if epoch <= CLASSIFIER_WARMUP_EPOCHS:
            warmup_lr = lr * (epoch / CLASSIFIER_WARMUP_EPOCHS)
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        train_loss, train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, scaler, epoch)
        val_loss, val_metrics, safety = validate(model, val_loader, criterion, epoch)

        scheduler.step()

        # Logging
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/train", train_metrics["accuracy"], epoch)
        writer.add_scalar("Acc/val", val_metrics["accuracy"], epoch)
        writer.add_scalar("ROC_AUC/val", val_metrics["roc_auc_macro"], epoch)
        writer.add_scalar("Safety/FPR", safety["false_positive_rate"], epoch)
        writer.add_scalar("Safety/FNR", safety["false_negative_rate"], epoch)

        logger.info(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"FPR: {safety['false_positive_rate']:.4f} | FNR: {safety['false_negative_rate']:.4f}"
        )

        # Checkpoint best model
        val_f1 = val_metrics["per_class"].get("dangerous_fire", {}).get("f1", 0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            ckpt_path = CHECKPOINT_DIR / "classifier_best.pt"
            torch.save(model.state_dict(), ckpt_path)
            logger.info(f"  -> Saved best model (dangerous_fire F1={val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= CLASSIFIER_EARLY_STOP_PATIENCE:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    writer.close()
    logger.info(f"Training complete. Best F1: {best_val_f1:.4f}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fire classifier")
    parser.add_argument("--train_dir", type=str, default="data/processed/classify/train")
    parser.add_argument("--val_dir", type=str, default="data/processed/classify/val")
    parser.add_argument("--epochs", type=int, default=CLASSIFIER_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=CLASSIFIER_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=CLASSIFIER_LR)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    train(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        resume_from=args.resume,
    )
