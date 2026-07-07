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


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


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

    torch.manual_seed(args.seed)
    if args.synthetic:
        ds = SyntheticLensing(n=args.synthetic, seed=args.seed)
    elif args.data_dir:
        ds = LensImageFolder(args.data_dir)
    else:
        ap.error("pass --data-dir or --synthetic N")
    classes = ds.classes

    n_val = max(1, int(len(ds) * args.val_frac))
    train_ds, val_ds = random_split(
        ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(args.seed)
    )
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    device = get_device()
    model = build_model(args.model, n_classes=len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * len(y)
            seen += len(y)
        sched.step()
        print(f"epoch {epoch + 1}/{args.epochs}  train_loss={running / seen:.4f}")

    logits, labels = collect_logits(model, val_dl, device)
    report = summarize(logits, labels, n_classes=len(classes))
    scaler = TemperatureScaler().fit(logits, labels)
    report.update(
        temperature=scaler.temperature,
        ece_after_temperature=ece(scaler(logits).softmax(1).detach(), labels),
        model=args.model,
        params=param_count(model),
        classes=list(classes),
        device=str(device),
        train_seconds=round(time.time() - t0, 1),
        n_train=len(train_ds),
        n_val=len(val_ds),
    )

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "model.pt")
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
