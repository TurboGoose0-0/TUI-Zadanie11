"""Ukážka funkčnosti: predikcia náhodných testovacích obrázkov alebo vlastného súboru.

python predict.py                  # 8 náhodných obrázkov z testu
python predict.py --image pes.jpg  # vlastný obrázok
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps

from data import eval_transform
from model import CLASSES, SimpleCNN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="results/augmentacia.pt")
    p.add_argument("--image")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    ckpt = torch.load(args.model, map_location="cpu")
    model = SimpleCNN()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = eval_transform(ckpt["mean"], ckpt["std"])

    if args.image:
        img = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
        items = [(ImageOps.fit(img, (32, 32)), None)]
    else:
        raw = np.load(f"{args.data_dir}/cifar10.npz")
        items = [(Image.fromarray(raw["x_test"][i]), int(raw["y_test"][i]))
                 for i in np.random.choice(len(raw["y_test"]), 8, replace=False)]

    with torch.no_grad():
        probs = model(torch.stack([tf(img) for img, _ in items])).softmax(1)

    fig, axes = plt.subplots(1, len(items), figsize=(2.2 * len(items), 3), squeeze=False)
    for ax, (img, label), pr in zip(axes[0], items, probs):
        k = int(pr.argmax())
        title = f"pred.: {CLASSES[k]} ({pr[k]:.0%})"
        if label is not None:
            title += f"\nskut.: {CLASSES[label]}"
        print(title.replace("\n", " | "))
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("predikcia.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
