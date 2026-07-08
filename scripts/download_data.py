#!/usr/bin/env python
"""Fetch datasets for LensBench.

Datasets:
  lenses-sample   Small (~5 MB) real DeepLense sample published in the
                  ML4SCI_GSoC GitHub repo (simulated strong-lensing images
                  with and without substructure). Good for wiring tests.
  model1          Full DeepLense multi-class set (no_sub/cdm/axion, 30k
                  single-channel .npy images per class). Distributed as Google
                  Drive archives from the canonical DeepLenseSim repo
                  (https://github.com/mwt5345/DeepLenseSim, Model_I):
                  training id 1QMVLpqag6S9JWqzmGM_pK4C0F1eBVIfV (30k/class),
                  testing id 1rUAKLLS3p9jDaL9R9m84JVKvMcUuVsO1 (5k/class).
                  Pass the id via --gdrive-id (needs `pip install gdown`).
                  Note: these popular links frequently hit Google Drive's
                  "too many accesses" quota; if gdown fails, download in a
                  browser and drop the archive into data/.
"""

import argparse
import ssl
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

LENSES_SAMPLE_URL = (
    "https://raw.githubusercontent.com/ML4SCI/ML4SCI_GSoC/main/"
    "DeepLense/Domain%20Adaptation/lenses.tgz"
)


def _urlopen(url: str):
    # python.org macOS installers don't wire CA certs into urllib; use certifi's
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    return urllib.request.urlopen(url, context=ctx)


def summarize_tree(root: Path) -> None:
    import numpy as np

    exts = (".npy", ".jpg", ".jpeg", ".png")
    files = [p for p in root.rglob("*") if p.suffix.lower() in exts]
    counts = Counter(p.parent.relative_to(root).as_posix() for p in files)
    for d, n in sorted(counts.items()):
        print(f"  {d}: {n} files")
    if files:
        example = files[0]
        if example.suffix == ".npy":
            arr = np.load(example, allow_pickle=True)
        else:
            from PIL import Image

            arr = np.asarray(Image.open(example))
        print(f"  example {example.name}: shape={arr.shape} dtype={arr.dtype}")


def fetch_lenses_sample(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tgz = out / "lenses.tgz"
    if not tgz.exists():
        print(f"downloading {LENSES_SAMPLE_URL}")
        with _urlopen(LENSES_SAMPLE_URL) as resp:
            tgz.write_bytes(resp.read())
    dest = out / "lenses-sample"
    dest.mkdir(exist_ok=True)
    with tarfile.open(tgz) as tf:
        tf.extractall(dest, filter="data")
    print(f"extracted to {dest}")
    summarize_tree(dest)


def fetch_model1(out: Path, gdrive_id: str | None) -> None:
    if not gdrive_id:
        raise SystemExit(
            "model1 needs --gdrive-id <id>. Find the current dataset link in the\n"
            "DeepLense test instructions via https://github.com/ML4SCI/DeepLense\n"
            "(GSoC 'Common Test I: Multi-Class Classification')."
        )
    import gdown

    out.mkdir(parents=True, exist_ok=True)
    archive = out / "model1_download"
    gdown.download(id=gdrive_id, output=str(archive), quiet=False)
    print(f"downloaded to {archive}; extract it into {out / 'model1'} with one folder per class")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["lenses-sample", "model1"], default="lenses-sample")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--gdrive-id", help="Google Drive file id for the model1 archive")
    args = ap.parse_args()

    if args.dataset == "lenses-sample":
        fetch_lenses_sample(args.out)
    else:
        fetch_model1(args.out, args.gdrive_id)


if __name__ == "__main__":
    main()
