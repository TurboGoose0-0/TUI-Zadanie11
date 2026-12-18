"""Vlastná kompaktná CNN pre CIFAR-10."""
import torch
from torch import nn

CLASSES = ["lietadlo", "auto", "vták", "mačka", "jeleň",
           "pes", "žaba", "kôň", "loď", "kamión"]


class SimpleCNN(nn.Module):
    """Dva konvolučné bloky (Conv -> ReLU -> MaxPool) a klasifikátor s 10 logitmi."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 3x32x32 -> 32x32x32
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 32x16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # -> 64x16x16
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 64x8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),  # logity; softmax je súčasťou CrossEntropyLoss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
