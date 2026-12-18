# Zadanie 11: Klasifikácia objektov na farebných obrázkoch (CIFAR-10)

Vlastná kompaktná CNN v PyTorch, trénovaná od začiatku.

## Spustenie

```bash
pip install -r requirements.txt
python prepare_data.py          # stiahne CIFAR-10 a uloží data/cifar10.npz
python train.py                 # oba varianty, 30 epoch
python predict.py               # ukážka na testovacích obrázkoch
```

Ak je server s CIFAR-10 nedostupný, dá sa použiť priečinok s obrázkami
(`train|test/<trieda>/*.jpg`, napr. GitHub zrkadlo YoongiKim/CIFAR-10-images):
`python prepare_data.py --from-folder CIFAR-10-images`.

Na počítači bez GPU:

```bash
python train.py --epochs 15 --subset 10000
```

Google Colab (Runtime -> Change runtime type -> GPU):

```
!git clone <link na váš repozitár>
%cd <názov repozitára>
!python train.py
```

## Dáta

CIFAR-10, `torchvision.datasets.CIFAR10` (stiahne sa automaticky), 32x32 RGB, 10 tried.
https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html

| Množina | Počet | Pôvod |
|---|---|---|
| tréning | 45 000 | oficiálny train, stratifikovane |
| validácia | 5 000 | oficiálny train, stratifikovane |
| test | 10 000 | oficiálny test, iba záverečné hodnotenie |

Normalizačný priemer a odchýlka sa počítajú iba z trénovacej časti.

## Model

Conv(3→32) → ReLU → MaxPool → Conv(32→64) → ReLU → MaxPool → Linear(4096→128) → ReLU → Linear(128→10).
Počet parametrov: 545 098. Loss: CrossEntropyLoss, optimalizátor: Adam (lr 0.001), batch 128, seed 42.

## Experimenty

| Variant | Augmentácia |
|---|---|
| baseline | žiadna |
| augmentacia | RandomCrop(32, padding=4) + RandomHorizontalFlip, iba na tréningu |

Ukladá sa model z epochy s najnižšou validačnou loss.

## Výsledky (30 epoch, CPU, seed 42)

| Variant | Train acc | Val acc | Test acc | Test macro F1 | Vybraná epocha | Čas učenia |
|---|---|---|---|---|---|---|
| baseline | 0.807 | 0.712 | 0.697 | 0.696 | 5 | 813 s |
| augmentácia | 0.799 | 0.758 | 0.760 | 0.759 | 30 | 888 s |

Baseline sa po 5. epoche preúča (validačná loss rastie z 0.84 na 2.58, tréningová presnosť 98 %).
Augmentácia zlepšuje test o 6,3 p. b. Najčastejšia zámena je mačka ↔ pes. Podrobnosti sú v správe.

Poznámka k dátam: obrázky boli pri vývoji načítané zo zrkadla vo formáte JPEG, nie z originálneho
archívu, takže sa výsledky môžu mierne líšiť od behu na pôvodných dátach.

## Výstupy (`results/`)

- `porovnanie.csv`: accuracy, macro F1, čas učenia, počet parametrov
- `krivky_ucenia.png`, `ukazky_tried.png`
- `matica_zamen_*.png`, `chyby_*.png`
- `report_po_triedach.txt`: metriky po triedach a najčastejšie zámeny
- `beh.json`: nastavenia a história učenia
