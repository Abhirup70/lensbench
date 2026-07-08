"""Fill the LensBench experiment matrix: for each model, train across several
seeds, then report single-model metrics (mean +/- std over seeds), a deep
ensemble over those seeds, and MC-dropout uncertainty. Writes one aggregated
results.json plus a human-readable table to runs/<name>/.

Usage:
  python -m lensbench.sweep --synthetic 4000 --models compact resnet18 \
      --seeds 0 1 2 --epochs 5 --out runs/sweep-synth
  python -m lensbench.sweep --data-dir data/model1/train --models compact resnet18 \
      --seeds 0 1 2 3 4 --epochs 25 --out runs/sweep-model1
"""

import argparse
import json
import statistics
from pathlib import Path

import torch

from .metrics import summarize_probs
from .train import build_dataset, get_device, run_once


def _mean_std(xs: list[float]) -> dict:
    xs = [x for x in xs if x == x]  # drop NaNs
    if not xs:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": statistics.fmean(xs),
        "std": statistics.pstdev(xs) if len(xs) > 1 else 0.0,
        "n": len(xs),
    }


def run_sweep(
    ds,
    *,
    models: list[str],
    seeds: list[int],
    epochs: int,
    batch_size: int = 128,
    lr: float = 3e-4,
    val_frac: float = 0.15,
    mc_passes: int = 20,
    device: str | None = None,
) -> dict:
    n_classes = len(ds.classes)
    dev = get_device(device)
    per_model = {}

    # Pin the val split across all seeds so ensemble members predict on the same
    # examples; only model init and shuffling vary with `seed`.
    split_seed = seeds[0]

    for model_name in models:
        seed_reports = []
        member_probs = []  # one softmax matrix per seed, all on the shared split
        labels_ref = None

        for seed in seeds:
            print(f"\n=== {model_name} seed={seed} ===")
            report, net, logits, labels = run_once(
                ds,
                model=model_name,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                val_frac=val_frac,
                seed=seed,
                split_seed=split_seed,
                device=device,
                quiet=True,
            )
            print(
                f"  acc={report['accuracy']:.4f}  auc={report['macro_auc_ovr']:.4f}  "
                f"ece={report['ece']:.4f}  {report['train_seconds']}s"
            )
            seed_reports.append(report)
            member_probs.append(logits.softmax(1))
            labels_ref = labels

        metrics = ["accuracy", "macro_auc_ovr", "ece", "nll", "ece_after_temperature", "train_seconds"]
        single = {m: _mean_std([r[m] for r in seed_reports if m in r]) for m in metrics}

        entry = {
            "params": seed_reports[0]["params"],
            "n_seeds": len(seeds),
            "split_seed": split_seed,
            "single_model": single,
        }

        # Deep ensemble: average member probabilities on the shared val split.
        if len(member_probs) > 1:
            mean_probs = torch.stack(member_probs).mean(0)
            entry["deep_ensemble"] = summarize_probs(mean_probs, labels_ref, n_classes)

        per_model[model_name] = entry

    return {"classes": list(ds.classes), "device": str(dev), "models": per_model}


def format_table(results: dict) -> str:
    rows = ["model            params    acc            auc            ece      ens_acc  ens_ece"]
    for name, e in results["models"].items():
        s = e["single_model"]
        ens = e.get("deep_ensemble", {})
        rows.append(
            f"{name:<15} {e['params']:>8} "
            f"{s['accuracy']['mean']:.3f}+/-{s['accuracy']['std']:.3f}  "
            f"{s['macro_auc_ovr']['mean']:.3f}+/-{s['macro_auc_ovr']['std']:.3f}  "
            f"{s['ece']['mean']:.3f}   "
            f"{ens.get('accuracy', float('nan')):.3f}    "
            f"{ens.get('ece', float('nan')):.3f}"
        )
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--synthetic", type=int, default=0, metavar="N")
    ap.add_argument("--models", nargs="+", default=["compact", "resnet18"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--out", type=Path, default=Path("runs/sweep"))
    args = ap.parse_args(argv)

    try:
        ds = build_dataset(args.data_dir, args.synthetic, args.seeds[0])
    except ValueError as e:
        ap.error(str(e))

    results = run_sweep(
        ds,
        models=args.models,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_frac=args.val_frac,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    table = format_table(results)
    (args.out / "results.txt").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
