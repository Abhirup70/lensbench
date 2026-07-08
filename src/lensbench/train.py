"""Train a lensing substructure classifier and write a full evaluation report
(accuracy, macro AUC, calibration before/after temperature scaling, parameter
count, wall-clock time, device) to runs/<name>/report.json.

Usage:
  python -m lensbench.train --synthetic 3000 --epochs 3          # pipeline test
  python -m lensbench.train --data-dir data/model1 --epochs 20   # real data
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from .data import LensImageFolder, SyntheticLensing
from .metrics import TemperatureScaler, collect_logits, ece, summarize
from .models import build_model, param_count


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_dataset(data_dir: Path | None, synthetic: int, seed: int):
    if synthetic:
        return SyntheticLensing(n=synthetic, seed=seed)
    if data_dir:
        return LensImageFolder(data_dir)
    raise ValueError("pass data_dir or synthetic > 0")


def run_once(
    ds,
    *,
    model: str = "compact",
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 3e-4,
    val_frac: float = 0.15,
    seed: int = 0,
    split_seed: int | None = None,
    device: str | None = None,
    quiet: bool = False,
) -> tuple[dict, nn.Module, torch.Tensor, torch.Tensor]:
    """Train one model and return (report, trained_model, val_logits, val_labels).

    `seed` controls model init and data-loader shuffling; `split_seed` (default
    = `seed`) controls the train/val partition. Pin `split_seed` across seeds to
    make a deep ensemble: members then predict on identical validation examples,
    so their probabilities can be averaged."""
    torch.manual_seed(seed)
    classes = ds.classes
    n_val = max(1, int(len(ds) * val_frac))
    split_seed = seed if split_seed is None else split_seed
    train_ds, val_ds = random_split(
        ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(split_seed)
    )
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    dev = get_device(device)
    net = build_model(model, n_classes=len(classes)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        running, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * len(y)
            seen += len(y)
        sched.step()
        if not quiet:
            print(f"epoch {epoch + 1}/{epochs}  train_loss={running / seen:.4f}")

    logits, labels = collect_logits(net, val_dl, dev)
    report = summarize(logits, labels, n_classes=len(classes))
    scaler = TemperatureScaler().fit(logits, labels)
    report.update(
        temperature=scaler.temperature,
        ece_after_temperature=ece(scaler(logits).softmax(1).detach(), labels),
        model=model,
        params=param_count(net),
        classes=list(classes),
        device=str(dev),
        seed=seed,
        split_seed=split_seed,
        train_seconds=round(time.time() - t0, 1),
        n_train=len(train_ds),
        n_val=len(val_ds),
    )
    return report, net, logits, labels


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, help="root with one subdirectory of .npy files per class")
    ap.add_argument("--synthetic", type=int, default=0, metavar="N", help="use N synthetic images instead of --data-dir")
    ap.add_argument("--model", default="compact", choices=["compact", "resnet18"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("runs/latest"))
    args = ap.parse_args(argv)

    try:
        ds = build_dataset(args.data_dir, args.synthetic, args.seed)
    except ValueError as e:
        ap.error(str(e))

    report, model, _, _ = run_once(
        ds,
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_frac=args.val_frac,
        seed=args.seed,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "model.pt")
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
