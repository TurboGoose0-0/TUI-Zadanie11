"""Trénovanie a porovnanie dvoch variantov CNN na CIFAR-10.

Variant A (baseline):     SimpleCNN bez augmentácie
Variant B (augmentacia):  tá istá sieť, náhodný orez + vodorovné preklopenie
Mení sa iba jedna vec, takže rozdiel vo výsledkoch možno pripísať augmentácii.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch import nn

from data import eval_transform, load_data, make_loader, train_transform
from model import CLASSES, SimpleCNN, count_parameters

VARIANTS = {"baseline": False, "augmentacia": True}  # názov -> augmentácia


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, preds, targets = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        preds.append(logits.argmax(1).cpu())
        targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return total_loss / len(targets), accuracy_score(targets, preds), preds, targets


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(data, out):
    fig, axes = plt.subplots(10, 8, figsize=(9, 12))
    for c, row in enumerate(axes):
        idx = data["train_idx"][data["train_labels"][data["train_idx"]] == c][:8]
        for ax, j in zip(row, idx):
            ax.imshow(data["train_images"][j])
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(CLASSES[c], rotation=0, ha="right", va="center")
    save_fig(fig, out / "ukazky_tried.png")


def plot_curves(histories, out):
    fig, axes = plt.subplots(len(histories), 2, figsize=(11, 4 * len(histories)), squeeze=False)
    for row, (name, h) in zip(axes, histories.items()):
        epochs = range(1, len(h["train_loss"]) + 1)
        for ax, key, label in zip(row, ["loss", "acc"], ["Loss", "Accuracy"]):
            ax.plot(epochs, h[f"train_{key}"], label="tréning")
            ax.plot(epochs, h[f"val_{key}"], label="validácia")
            ax.axvline(h["best_epoch"], color="gray", ls="--", label="vybraná epocha")
            ax.set_title(f"{name}: {label}")
            ax.set_xlabel("epocha")
            ax.legend()
    save_fig(fig, out / "krivky_ucenia.png")


def plot_confusion(y_true, y_pred, name, out):
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=range(10)),
                           display_labels=CLASSES).plot(ax=ax, xticks_rotation=45,
                                                        cmap="Blues", colorbar=False)
    ax.set_title(f"Matica zámen (test): {name}")
    ax.set_xlabel("predikovaná trieda")
    ax.set_ylabel("skutočná trieda")
    save_fig(fig, out / f"matica_zamen_{name}.png")


def plot_errors(images, y_true, y_pred, name, out, n=25):
    wrong = np.flatnonzero(y_true != y_pred)
    pick = np.random.default_rng(0).choice(wrong, size=min(n, len(wrong)), replace=False)
    fig, axes = plt.subplots(5, 5, figsize=(10, 11))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, pick):
        ax.imshow(images[i])
        ax.set_title(f"skut.: {CLASSES[y_true[i]]}\npred.: {CLASSES[y_pred[i]]}", fontsize=9)
    fig.suptitle(f"Nesprávne klasifikované testovacie obrázky: {name}")
    save_fig(fig, out / f"chyby_{name}.png")


def top_confusions(y_true, y_pred, k=5):
    cm = confusion_matrix(y_true, y_pred, labels=range(10))
    np.fill_diagonal(cm, 0)
    order = np.argsort(cm, axis=None)[::-1][:k]
    return [f"{CLASSES[i]} -> {CLASSES[j]}: {cm[i, j]}x"
            for i, j in (divmod(int(o), 10) for o in order)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subset", type=int, default=None,
                   help="menšia trénovacia podmnožina (napr. 10000) pre pomalý počítač")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_data(args.data_dir, subset=args.subset, seed=args.seed)
    plain = eval_transform(data["mean"], data["std"])
    sizes = {"train": len(data["train_idx"]), "val": len(data["val_idx"]),
             "test": len(data["test_labels"])}
    print(f"Zariadenie: {device} | veľkosti množín: {sizes}")
    plot_examples(data, out)

    def loader(split, transform, shuffle=False):
        if split == "test":
            images, labels = data["test_images"], data["test_labels"]
            idx = np.arange(len(labels))
        else:
            images, labels = data["train_images"], data["train_labels"]
            idx = data[f"{split}_idx"]
        return make_loader(images, labels, idx, transform, args.batch_size,
                           shuffle, args.seed, args.workers)

    criterion = nn.CrossEntropyLoss()
    histories, models, rows = {}, {}, []

    # 1. fáza: trénovanie. Testovacia množina sa tu vôbec nepoužíva.
    for name, augment in VARIANTS.items():
        set_seed(args.seed)  # rovnaká inicializácia pre oba varianty
        model = SimpleCNN().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        train_loader = loader("train", train_transform(data["mean"], data["std"], augment), True)
        val_loader = loader("val", plain)
        h = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        best_loss, train_time = float("inf"), 0.0
        ckpt = out / f"{name}.pt"
        print(f"\n=== {name} ({count_parameters(model):,} parametrov) ===")

        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_time += time.perf_counter() - start
            va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)
            for key, value in zip(h, [tr_loss, tr_acc, va_loss, va_acc]):
                h[key].append(value)
            if va_loss < best_loss:  # výber modelu podľa validácie
                best_loss, h["best_epoch"] = va_loss, epoch
                torch.save({"state_dict": model.state_dict(),
                            "mean": data["mean"], "std": data["std"]}, ckpt)
            print(f"epocha {epoch:2d}: train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                  f"val loss {va_loss:.3f} acc {va_acc:.3f}")

        model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
        histories[name], models[name] = h, model
        # Tréningová presnosť bez augmentácie, aby sa dala porovnať s validačnou.
        _, clean_train_acc, _, _ = evaluate(model, loader("train", plain), criterion, device)
        _, val_acc, val_pred, val_true = evaluate(model, val_loader, criterion, device)
        rows.append({
            "variant": name, "augmentacia": augment, "parametre": count_parameters(model),
            "najlepsia_epocha": h["best_epoch"], "cas_ucenia_s": round(train_time, 1),
            "train_acc": clean_train_acc, "val_acc": val_acc,
            "val_macro_f1": f1_score(val_true, val_pred, average="macro"),
        })

    plot_curves(histories, out)

    # 2. fáza: záverečné vyhodnotenie na oficiálnom teste.
    test_loader = loader("test", plain)
    reports = []
    for row in rows:
        name = row["variant"]
        _, acc, pred, true = evaluate(models[name], test_loader, criterion, device)
        row["test_acc"] = acc
        row["test_macro_f1"] = f1_score(true, pred, average="macro")
        plot_confusion(true, pred, name, out)
        plot_errors(data["test_images"], true, pred, name, out)
        reports.append(f"=== {name} ===\n"
                       + classification_report(true, pred, labels=range(10),
                                               target_names=CLASSES, digits=3, zero_division=0)
                       + "Najčastejšie zámeny (skutočná -> predikovaná):\n  "
                       + "\n  ".join(top_confusions(true, pred)))

    table = pd.DataFrame(rows)
    table.to_csv(out / "porovnanie.csv", index=False)
    (out / "report_po_triedach.txt").write_text("\n\n".join(reports), encoding="utf-8")
    config = {**vars(args), "device": str(device), "sizes": sizes,
              "mean": data["mean"], "std": data["std"],
              "torch": torch.__version__, "histories": histories}
    (out / "beh.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\n" + table.to_string(index=False))
    print("\n" + "\n\n".join(reports))
    print(f"\nVýsledky sú v priečinku {out}/")


if __name__ == "__main__":
    main()
