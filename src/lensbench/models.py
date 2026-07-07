"""Model zoo. The point of LensBench is that small models + good calibration
can compete with heavyweight ones, so every model exposes a dropout layer for
MC-dropout uncertainty and reports its parameter count."""

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )


class CompactCNN(nn.Module):
    """~500k-parameter baseline that trains in minutes on an M-series GPU."""

    def __init__(self, n_classes: int = 3, in_ch: int = 1, width: int = 32, p_drop: float = 0.2):
        super().__init__()
        w = width
        self.features = nn.Sequential(ConvBlock(in_ch, w), ConvBlock(w, 2 * w), ConvBlock(2 * w, 4 * w))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_drop), nn.Linear(4 * w, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(name: str, n_classes: int = 3, p_drop: float = 0.2) -> nn.Module:
    if name == "compact":
        return CompactCNN(n_classes=n_classes, p_drop=p_drop)
    if name == "resnet18":
        from torchvision.models import resnet18

        m = resnet18(weights=None, num_classes=n_classes)
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Sequential(nn.Dropout(p_drop), nn.Linear(m.fc.in_features, n_classes))
        return m
    raise ValueError(f"unknown model {name!r}")


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
