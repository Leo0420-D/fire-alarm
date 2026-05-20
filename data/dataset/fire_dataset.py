"""
PyTorch Dataset for fire classification (ConvNeXt).
Expects ImageFolder-style layout under data/processed/classify/.
"""
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset


class FireClassificationDataset(Dataset):
    """Loads images from an ImageFolder directory structure.

    Expected layout:
        root/
            dangerous_fire/
            safe_lab_equipment/
            smoke_only/
            no_hazard/
    """

    def __init__(self, root: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []

        class_dirs = sorted([d for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {d.name: i for i, d in enumerate(class_dirs)}
        self.idx_to_class = {i: d.name for d, i in self.class_to_idx.items()}

        for class_dir in class_dirs:
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((str(img_path), self.class_to_idx[class_dir.name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, torch.tensor(label, dtype=torch.long)

    @property
    def num_classes(self):
        return len(self.class_to_idx)
