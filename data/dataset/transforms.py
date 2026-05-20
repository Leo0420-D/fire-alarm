"""
Data augmentation pipelines for fire detection and classification.
Uses albumentations for fast, GPU-compatible transforms.
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_classification_transforms(img_size: int = 224, is_train: bool = True):
    """Augmentation pipeline for the ConvNeXt classifier."""
    if is_train:
        return A.Compose([
            A.RandomResizedCrop(img_size, img_size, scale=(0.6, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.3),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1, p=0.6),
            A.RandomGamma(p=0.3),
            A.CLAHE(p=0.2),
            A.GaussNoise(p=0.2),
            A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=0.2),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])


def get_detection_transforms(img_size: int = 640, is_train: bool = True):
    """Augmentation pipeline for the YOLOv8 detector."""
    if is_train:
        return A.Compose([
            A.RandomResizedCrop(img_size, img_size, scale=(0.5, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.HueSaturationValue(p=0.2),
            A.CLAHE(p=0.1),
            A.RandomGamma(p=0.2),
            A.Blur(blur_limit=5, p=0.1),
            A.CoarseDropout(max_holes=4, p=0.1),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
