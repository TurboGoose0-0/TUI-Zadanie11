"""Príprava datasetu CIFAR-10 do jedného súboru data/cifar10.npz (uint8 polia).

Predvolene sa dáta stiahnu cez torchvision.datasets.CIFAR10.
Ak je server nedostupný, dá sa použiť priečinok s obrázkami v štruktúre
<priečinok>/{train,test}/<trieda>/*.jpg|png  (napr. GitHub zrkadlo YoongiKim/CIFAR-10-images):

    python prepare_data.py
    python prepare_data.py --from-folder CIFAR-10-images
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]  # poradie tried CIFAR-10


def from_torchvision(root):
    from torchvision import datasets
    train = datasets.CIFAR10(root, train=True, download=True)
    test = datasets.CIFAR10(root, train=False, download=True)
    return (train.data, np.array(train.targets), test.data, np.array(test.targets))


def from_folder(folder):
    def read(split):
        images, labels = [], []
        for label, name in enumerate(CLASS_NAMES):
            for f in sorted((Path(folder) / split / name).glob("*")):
                images.append(np.array(Image.open(f).convert("RGB")))
                labels.append(label)
        return np.stack(images), np.array(labels)
    return (*read("train"), *read("test"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--from-folder")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()
    xtr, ytr, xte, yte = from_folder(args.from_folder) if args.from_folder \
        else from_torchvision(args.data_dir)
    assert xtr.shape == (50000, 32, 32, 3) and xte.shape == (10000, 32, 32, 3), "nečakaný tvar dát"
    assert np.bincount(ytr).tolist() == [5000] * 10 and np.bincount(yte).tolist() == [1000] * 10
    Path(args.data_dir).mkdir(exist_ok=True)
    np.savez_compressed(Path(args.data_dir) / "cifar10.npz",
                        x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)
    print("Uložené:", Path(args.data_dir) / "cifar10.npz", xtr.shape, xte.shape)


if __name__ == "__main__":
    main()
