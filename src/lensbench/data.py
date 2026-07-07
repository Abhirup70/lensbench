"""Datasets for DeepLense-style strong lensing images.

Real data: a root directory with one subdirectory per class, each holding
single-channel images stored as .npy files of shape (H, W) or (1, H, W).
This matches how the ML4SCI DeepLense datasets are distributed.

Synthetic data: a cheap stand-in generator so the full train/eval pipeline can
run end-to-end without the multi-GB downloads. It mimics the three DeepLense
classes visually (smooth arc, point-like subhalos, wave-like interference) but
carries no physics — never report results on it.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_CLASSES = ("no_sub", "cdm", "axion")
IMG_EXTENSIONS = (".npy", ".jpg", ".jpeg", ".png")


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 2:
        img = img[None, ...]
    elif img.ndim == 3 and img.shape[0] not in (1, 3) and img.shape[-1] in (1, 3):
        img = np.transpose(img, (2, 0, 1))
    x = torch.from_numpy(img.copy())
    std, mean = torch.std_mean(x)
    return (x - mean) / (std + 1e-8)


class LensImageFolder(Dataset):
    """root/<class_name>/**/*.{npy,jpg,png}, one single-channel image per file;
    labels come from the subdirectory names (sorted)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.classes = sorted(d.name for d in self.root.iterdir() if d.is_dir())
        if not self.classes:
            raise FileNotFoundError(f"no class subdirectories under {self.root}")
        self.samples = [
            (p, i)
            for i, c in enumerate(self.classes)
            for p in sorted((self.root / c).rglob("*"))
            if p.suffix.lower() in IMG_EXTENSIONS
        ]
        if not self.samples:
            raise FileNotFoundError(f"no image files under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        if path.suffix.lower() == ".npy":
            img = np.load(path, allow_pickle=True)
            if img.dtype == object:
                # some DeepLense files wrap the image in an object array
                img = img.item() if img.shape == () else img[0]
        else:
            from PIL import Image

            img = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        return _to_tensor(img), label


class SyntheticLensing(Dataset):
    """Pipeline-test stand-in for DeepLense images.

    class 0 (no_sub): smooth Einstein-ring arc
    class 1 (cdm):    arc + a few point-like blobs (subhalo-like)
    class 2 (axion):  arc + coherent stripe pattern (interference-like)
    """

    classes = list(DEFAULT_CLASSES)

    def __init__(self, n: int = 3000, size: int = 64, seed: int = 0, noise: float = 0.08):
        self.n, self.size, self.seed, self.noise = n, size, seed, noise
        lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        self._yy, self._xx = np.meshgrid(lin, lin, indexing="ij")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        label = idx % len(self.classes)
        xx, yy = self._xx, self._yy

        cx, cy = rng.uniform(-0.15, 0.15, size=2)
        r0 = rng.uniform(0.35, 0.6)
        width = rng.uniform(0.05, 0.12)
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        img = np.exp(-((r - r0) ** 2) / (2 * width**2))

        if label == 1:
            for _ in range(rng.integers(2, 5)):
                bx, by = rng.uniform(-0.7, 0.7, size=2)
                bw = rng.uniform(0.02, 0.05)
                amp = rng.uniform(0.4, 0.9)
                img += amp * np.exp(-(((xx - bx) ** 2 + (yy - by) ** 2)) / (2 * bw**2))
        elif label == 2:
            angle = rng.uniform(0, np.pi)
            freq = rng.uniform(15, 30)
            phase = rng.uniform(0, 2 * np.pi)
            stripes = np.cos(freq * (xx * np.cos(angle) + yy * np.sin(angle)) + phase)
            img *= 1 + 0.5 * stripes

        img += rng.normal(0, self.noise, img.shape).astype(np.float32)
        return _to_tensor(img), label
