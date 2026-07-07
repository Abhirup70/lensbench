# LensBench

**Efficient, uncertainty-aware deep learning for dark matter substructure
classification in strong gravitational lensing images.**

Strong gravitational lenses distort the light of background galaxies, and the
distortion pattern carries fingerprints of dark matter substructure. The
[ML4SCI DeepLense](https://github.com/ML4SCI/DeepLense) simulations pose this
as a three-way classification: no substructure (`no_sub`), cold dark matter
subhalos (`cdm`), and axion-like vortices (`axion`).

Most published models for this task are large and report no calibration.
LensBench asks: **how well can compact models — trainable on a consumer laptop
GPU — do on this task, and how trustworthy are their probabilities?** Every
run reports accuracy, macro AUC, expected calibration error before/after
temperature scaling, parameter count, and wall-clock training time.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# end-to-end pipeline check on synthetic stand-in data (no download needed)
.venv/bin/python -m lensbench.train --synthetic 3000 --epochs 3

# small real DeepLense sample (~5 MB)
.venv/bin/python scripts/download_data.py --dataset lenses-sample

# full multi-class dataset (see scripts/download_data.py --dataset model1)
.venv/bin/python -m lensbench.train --data-dir data/model1 --epochs 20
```

Training auto-selects Apple `mps` / `cuda` / `cpu`.

## Layout

- `src/lensbench/data.py` — DeepLense `.npy` folder loader + synthetic stand-in generator
- `src/lensbench/models.py` — model zoo (compact CNN baseline, adapted ResNet-18)
- `src/lensbench/metrics.py` — accuracy/AUC, ECE, temperature scaling, MC dropout
- `src/lensbench/train.py` — training CLI; writes `runs/<name>/report.json`
- `scripts/download_data.py` — dataset fetchers
- `docs/PAPER_PLAN.md` — target venues, contribution statement, experiment matrix
- `docs/READING_LIST.md` — annotated papers to read, in order

## Status

- [x] Pipeline runs end-to-end (synthetic data)
- [ ] Full DeepLense Model I dataset downloaded and verified
- [ ] Baseline results: compact CNN vs ResNet-18 (accuracy, AUC, ECE)
- [ ] UQ study: temperature scaling vs MC dropout vs deep ensembles
- [ ] Comparison against published DeepLense results
- [ ] Interactive demo UI
- [ ] Paper draft (see docs/PAPER_PLAN.md)
