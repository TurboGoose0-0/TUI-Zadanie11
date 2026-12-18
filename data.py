"""Načítanie CIFAR-10, rozdelenie na tréning/validáciu/test a transformácie."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ImageSubset(Dataset):
    """Vybrané obrázky (podľa indexov) s vlastnou transformáciou."""

    def __init__(self, images, labels, indices, transform):
        self.images, self.labels = images, labels
        self.indices, self.transform = indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return self.transform(Image.fromarray(self.images[j])), int(self.labels[j])


def eval_transform(mean, std):
    """Bez náhodných úprav: pre validáciu, test a predikciu."""
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def train_transform(mean, std, augment):
    """Augmentácia (náhodný orez a preklopenie) sa používa iba pri tréningu."""
    steps = []
    if augment:
        steps += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


def load_data(root="data", val_size=5000, subset=None, seed=42):
    """Vráti surové dáta, indexy splitov a normalizačné konštanty."""
    path = Path(root) / "cifar10.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} neexistuje, najprv spustite: python prepare_data.py")
    raw = np.load(path)
    y = raw["y_train"]

    # Stratifikované rozdelenie oficiálnej trénovacej množiny.
    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=val_size, stratify=y, random_state=seed)

    # Voliteľná menšia trénovacia podmnožina, rovnaká pre oba varianty.
    if subset is not None and subset < len(train_idx):
        train_idx, _ = train_test_split(
            train_idx, train_size=subset, stratify=y[train_idx], random_state=seed)

    # Priemer a odchýlka sa počítajú IBA z trénovacích obrázkov.
    pixels = raw["x_train"][train_idx].astype(np.float32) / 255.0
    mean = [float(v) for v in pixels.mean(axis=(0, 1, 2))]
    std = [float(v) for v in pixels.std(axis=(0, 1, 2))]

    return {
        "train_images": raw["x_train"], "train_labels": y,
        "train_idx": train_idx, "val_idx": val_idx,
        "test_images": raw["x_test"], "test_labels": raw["y_test"],
        "mean": mean, "std": std,
    }


def make_loader(images, labels, indices, transform, batch_size, shuffle, seed=42, workers=2):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(ImageSubset(images, labels, indices, transform),
                      batch_size=batch_size, shuffle=shuffle, generator=generator,
                      num_workers=workers, pin_memory=torch.cuda.is_available())
