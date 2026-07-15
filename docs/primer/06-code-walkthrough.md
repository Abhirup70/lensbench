# The code, file by file

**What you'll understand after reading this.** This chapter walks through every source file in LensBench in the order data flows through them: how images get loaded and normalized, what the two neural networks look like, the exact training recipe, how each trust metric from [05-trusting-the-model.md](05-trusting-the-model.md) is computed, how the experiment sweep assembles a results table, and what every field in a `report.json` means — using a real report from this repo as the worked example. By the end you should be able to open any file and know why every function exists.

## The 30-second architecture

LensBench is deliberately small: five Python modules under `src/lensbench/`, one download script, one test file. Data flows one way.

```mermaid
flowchart LR
    DL[scripts/download_data.py<br/>fetch datasets] --> D[data.py<br/>LensImageFolder /<br/>SyntheticLensing]
    D --> T[train.py<br/>run_once: split, train,<br/>evaluate, calibrate]
    M[models.py<br/>compact CNN / resnet18] --> T
    T --> ME[metrics.py<br/>accuracy, AUC, ECE, NLL,<br/>temperature scaling]
    ME --> R[runs/name/report.json]
    T --> S[sweep.py<br/>models × seeds<br/>+ deep ensemble]
    S --> RS[runs/name/results.json + .txt]
```

Everything downstream of `data.py` only ever sees a standardized single-channel image tensor and an integer label, so the rest of the pipeline doesn't care whether the image came from a real DeepLense `.npy` file or the synthetic generator.

## [data.py](../../src/lensbench/data.py) — getting images into tensors

### `_to_tensor`: per-image standardization

Every image, whatever its source, passes through `_to_tensor`. It converts to `float32`, makes sure the channel dimension comes first, then does the important part:

```python
std, mean = torch.std_mean(x)
return (x - mean) / (std + 1e-8)
```

This is **per-image standardization**: each image is shifted and scaled so its own pixels have mean 0 and standard deviation 1. Think of it as an auto-contrast button — every image ends up at the same overall brightness and contrast, so the network learns from *shapes*, not from whether one file happened to be stored 100× brighter than another. It also keeps numbers in a range that gradient descent handles well (see [04-deep-learning-primer.md](04-deep-learning-primer.md)). The analogy breaks down in one spot: auto-contrast destroys absolute brightness, which can be real information. Here that's an acceptable loss, because the three classes differ by *morphology* — the spatial pattern — not total flux. The `1e-8` prevents a divide-by-zero on a perfectly uniform image.

### `LensImageFolder`: the folder-per-class convention

Real data is loaded by directory layout alone: `root/<class_name>/**/*.npy` (or `.jpg`/`.jpeg`/`.png`). Class names are the subdirectory names, **sorted alphabetically**, and the label is the class's index in that sorted list — so `("axion", "cdm", "no_sub")` would map to labels 0, 1, 2 respectively if all three folders exist. There is no manifest file to maintain: drop files into folders and you're done. Two quirks it handles: some DeepLense `.npy` files wrap the image in a NumPy object array (it unwraps them), and non-`.npy` images are converted to grayscale via PIL's `convert("L")`.

### `SyntheticLensing`: the fake data, and why you must never publish on it

The synthetic generator exists so the whole pipeline can run end-to-end without a multi-gigabyte download. Each item is generated deterministically from `seed * 1_000_003 + idx`, so the "dataset" is reproducible without storing anything. It draws a soft ring (a Gaussian bump around a random radius — a cartoon Einstein ring, see [02-gravitational-lensing.md](02-gravitational-lensing.md)), then per class:

- **class 0 (`no_sub`)**: just the smooth ring.
- **class 1 (`cdm`)**: the ring plus 2–4 small bright Gaussian blobs — cartoon subhalos.
- **class 2 (`axion`)**: the ring multiplied by a cosine stripe pattern — cartoon interference fringes.

These mimic the *visual vocabulary* of the three real classes ([03-the-three-classes.md](03-the-three-classes.md)) but the docstring is blunt about the limits: it "carries no physics — never report results on it." A classifier scoring 99% here has learned to count blobs and spot stripes, which says nothing about performance on physically simulated lenses. It's a plumbing test, not a benchmark.

## [models.py](../../src/lensbench/models.py) — the two networks

The module docstring states the project thesis: small models plus good calibration can compete with heavyweight ones, so "every model exposes a dropout layer for MC-dropout uncertainty and reports its parameter count."

**`CompactCNN`** is the baseline: three `ConvBlock`s (each is two 3×3 convolutions with batch-norm and ReLU, then a 2× downsampling max-pool), widths 32 → 64 → 128, then a global average pool, `Dropout(0.2)`, and a single linear layer to the class scores. Because the head pools spatially before classifying, it works at any input size. Its docstring says "~500k-parameter"; the actual count with default width is 287,267 for the default three classes (the worked-example report below shows 287,138 because its head only has two classes).

**`resnet18`** comes from torchvision with `weights=None` — trained from scratch, no ImageNet pretraining — and two surgical edits: `conv1` is replaced to accept 1 input channel instead of RGB's 3, and the final `fc` layer is replaced by `Dropout(p_drop)` followed by a fresh linear layer, so the big model has the dropout layer that MC dropout needs, just like the small one.

`param_count` sums the trainable parameters; it goes into every report so accuracy claims always come attached to a model-size price tag.

## [train.py](../../src/lensbench/train.py) — one training run, start to finish

**`get_device`** picks the compute device: an explicit request wins, otherwise Apple `mps` (the Mac's GPU) if available, then `cuda`, then `cpu`.

**`build_dataset`** returns `SyntheticLensing(n=synthetic, seed=seed)` if a synthetic count was given, else `LensImageFolder(data_dir)`, else raises.

**`run_once`** is the heart of the project — one complete experiment as a reusable function. The recipe, in order:

1. `torch.manual_seed(seed)` — makes weight initialization and shuffling reproducible.
2. Split off a validation fraction (default 15%) with `random_split`, using a generator seeded by `split_seed`. Crucially, `split_seed` is a *separate* knob from `seed` (defaulting to it): its docstring explains that pinning `split_seed` across runs lets ensemble members "predict on identical validation examples, so their probabilities can be averaged." That one line is what makes deep ensembles possible in `sweep.py`.
3. Build the model, an **AdamW** optimizer (a standard gradient-descent variant; `weight_decay=1e-4` gently pulls weights toward zero to discourage overfitting), a **cosine-annealing schedule** (the learning rate glides smoothly from `3e-4` down toward zero over the epochs — big steps early, fine adjustments late), and cross-entropy loss.
4. The training loop: for each epoch, for each batch — forward pass, loss, backward pass, optimizer step — printing the average training loss per epoch.
5. Evaluation: `collect_logits` on the validation set, `summarize` for the metrics, then fit a `TemperatureScaler` and record the calibration error after scaling too.

It returns `(report, trained_model, val_logits, val_labels)` — the raw logits are returned precisely so `sweep.py` can build ensembles from them.

The **CLI** (`python -m lensbench.train`) exposes the main knobs as flags (`--synthetic`, `--data-dir`, `--model`, `--epochs`, `--batch-size`, `--lr`, `--val-frac`, `--seed`, `--out`) and writes two files into `--out` (default `runs/latest`): the trained weights `model.pt` and `report.json`.

## [metrics.py](../../src/lensbench/metrics.py) — the trust machinery

This file implements the ideas from [05-trusting-the-model.md](05-trusting-the-model.md); here's what each function actually does.

- **`collect_logits`** runs the model in evaluation mode over a data loader, with gradients off, and returns all logits (raw pre-probability scores) and labels on the CPU.
- **`ece`** is expected calibration error: predictions are sorted into 15 equal-width confidence bins, and within each bin the gap between average confidence and actual accuracy is measured, weighted by how many predictions landed in the bin. Zero means "when the model says 80%, it's right 80% of the time."
- **`TemperatureScaler`** implements post-hoc calibration from Guo et al. 2017 ([arXiv:1706.04599](https://arxiv.org/abs/1706.04599)). It learns a single scalar $T$ and returns the rescaled logits $z / T$ — every logit divided by the same temperature — so the caller's softmax yields $\text{softmax}(z / T)$. $T > 1$ softens overconfident probabilities toward uniform; $T < 1$ sharpens underconfident ones. Because one number can't reorder scores, accuracy is untouched — only confidence changes. The parameter is stored as $\log T$ so $T$ stays positive, and it's fit on validation logits with the LBFGS optimizer.
- **`mc_dropout_probs`** implements MC dropout (Gal & Ghahramani 2016, [arXiv:1506.02142](https://arxiv.org/abs/1506.02142)): the model is put in eval mode, then *only* the `nn.Dropout` modules are flipped back to train mode — batch-norm statistics stay frozen, a subtle but standard-bug-avoiding detail — and predictions from 20 stochastic passes are averaged.
- **`nll`** is mean negative log-likelihood: the average of $-\log p(\text{true class})$, clamped so a probability of exactly zero can't produce infinity. It punishes confident wrong answers hard.
- **`summarize_probs`** turns a probability matrix into the metric dict: accuracy, macro one-vs-rest AUC, ECE, NLL, and a confusion matrix. It exists separately from `summarize` because ensembles and MC dropout produce *averaged probabilities* with "no single logit tensor to temperature-scale."
- **The non-finite guard**: if probabilities are non-finite or only one class appears in the labels, AUC is genuinely meaningless, so `summarize_probs` reports `NaN` "rather than crashing so the rest of the sweep still completes." On top of that, `summarize` issues a loud `RuntimeWarning` when validation logits contain NaN/inf, suggesting a lower `--lr` or rerunning on cpu/cuda since it "usually means training diverged … or an MPS numerical issue." This guard was born from a real bug — more on that in the report walkthrough.

## [sweep.py](../../src/lensbench/sweep.py) — filling the experiment matrix

`run_sweep` loops over every `(model, seed)` pair and calls `run_once` for each. Three design decisions matter:

1. **Pinned split**: `split_seed = seeds[0]` for *every* run, so all seeds of all models are validated on the same examples. Only initialization and shuffling vary.
2. **Mean ± std aggregation**: for each metric, `_mean_std` reports mean, standard deviation, and `n` across seeds — dropping NaNs first (the `x == x` trick: NaN is the only value not equal to itself). A single seed's number can mislead; the spread tells you how much is luck.
3. **Deep ensemble** (Lakshminarayanan et al. 2017, [arXiv:1612.01474](https://arxiv.org/abs/1612.01474)): when there's more than one seed, the members' softmax probabilities — all on that shared split — are averaged and scored with `summarize_probs`. It's like polling several independently trained experts instead of trusting one; the caveat is that the "experts" saw the same training data and differ only in their random starting points and batch order, so they're less independent than the analogy suggests.

The CLI writes `results.json` (full nested numbers) and `results.txt` (a one-row-per-model table: params, acc, auc, ece, ensemble acc/ece) into `--out`.

## [scripts/download_data.py](../../scripts/download_data.py) — the two datasets

- **`lenses-sample`** (~5 MB): a real DeepLense sample tarball fetched straight from the ML4SCI_GSoC GitHub repo — a *binary* set (`no_sub` vs `sub`), good for wiring tests. The download uses a `certifi` SSL context because python.org's macOS installers don't wire CA certificates into `urllib`. After extraction, `summarize_tree` prints per-folder file counts and one example's shape/dtype so you can eyeball the layout.
- **`model1`**: the full three-class DeepLense Model I set (30k `.npy` images per class for training, 5k for testing), distributed as Google Drive archives from the canonical DeepLenseSim repo; the file ids are in the docstring and you pass one via `--gdrive-id` (requires `gdown`). The docstring is honest about the practical reality: "these popular links frequently hit Google Drive's 'too many accesses' quota; if gdown fails, download in a browser and drop the archive into `data/`." That quota is currently the project's main data blocker.

## [tests/test_smoke.py](../../tests/test_smoke.py) — what the 8 tests protect

| Test | Guards against |
|---|---|
| `test_synthetic_shapes` | The generator breaking its contract: shape `(1, 64, 64)`, labels in 0–2 |
| `test_forward_and_params` | The compact model not producing `(batch, 3)` outputs, or silently growing past 2M params — the "compact" claim itself |
| `test_temperature_scaling_reduces_overconfident_ece` | A scaler that makes calibration *worse* on deliberately overconfident random logits |
| `test_summarize_computes_real_auc_not_nan` | Regression for the AUC bug: a clearly separable problem must yield a finite AUC > 0.95, not NaN |
| `test_summarize_warns_on_nonfinite_logits` | The diverged-run warning going silent |
| `test_auc_undefined_with_single_class` | NaN being the *correct* answer when only one class is present — the guard must not "fix" this case |
| `test_nll_lower_when_confident_and_correct` | The NLL sign/direction being wrong |
| `test_deep_ensemble_beats_or_matches_single_seed` | The whole sweep path: 2 seeds on CPU, aggregation counts `n=2`, and a `deep_ensemble` entry exists with a valid probability. (Despite its name, it asserts the ensemble *ran and is valid*, not that it won.) |

## How to run everything

From the [README](../../README.md), verbatim:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# end-to-end pipeline check on synthetic stand-in data (no download needed)
.venv/bin/python -m lensbench.train --synthetic 3000 --epochs 3

# small real DeepLense sample (~5 MB)
.venv/bin/python scripts/download_data.py --dataset lenses-sample

# full multi-class dataset (see scripts/download_data.py --dataset model1)
.venv/bin/python -m lensbench.train --data-dir data/model1 --epochs 20

# fill the experiment matrix: models x seeds, with deep-ensemble UQ,
# aggregated as mean +/- std into runs/<name>/results.{json,txt}
.venv/bin/python -m lensbench.sweep --data-dir data/model1/train \
    --models compact resnet18 --seeds 0 1 2 --epochs 25 --out runs/sweep-model1
```

Tests run with `.venv/bin/pytest`.

## Anatomy of a report.json

Here is [runs/lenses-sample-compact/report.json](../../runs/lenses-sample-compact/report.json), a real run of the compact CNN on the binary `lenses-sample` data, field by field:

- **`accuracy: 0.692`** — 69.2% of the 1,500 validation images classified correctly.
- **`macro_auc_ovr: NaN`** — ranking quality averaged one-vs-rest across classes; here it's NaN, and that's a fossil. This report was produced *before* commit `fb6ac8b`, whose message describes the bug: the old code "was swallowing non-finite logits into NaN" silently. Note `"device": "mps"` — the very situation today's `summarize` warns about loudly. The current code would either compute a real AUC or tell you the run diverged.
- **`ece: 0.086`** — before calibration, the model's stated confidence is off from its actual accuracy by about 8.6 points on average.
- **`confusion_matrix: [[320, 449], [13, 718]]`** — rows are true classes, columns predictions, in `classes` order. Read it: of 769 true `no_sub` images, 449 were wrongly called `sub`; of 731 true `sub`, only 13 were missed. The model is heavily biased toward crying "substructure" — exactly the kind of failure a bare accuracy number hides.
- **`temperature: 0.78`** — the fitted $T$. Interestingly it's *below* 1: this model was underconfident, so calibration *sharpened* its probabilities rather than the usual softening.
- **`ece_after_temperature: 0.079`** — calibration error after scaling; a modest improvement from 0.086.
- **`model: "compact"`, `params: 287138`** — which architecture, and its size.
- **`classes: ["no_sub", "sub"]`** — the sorted folder names; two classes because this is the sample dataset, not the three-class Model I.
- **`device: "mps"`, `train_seconds: 132.4`** — trained on the Mac GPU in about two minutes; the efficiency claim, receipted.
- **`n_train: 8500`, `n_val: 1500`** — the 85/15 split.

One last honesty note: because this report predates the harness commit, it also lacks the `nll`, `seed`, and `split_seed` fields that today's `run_once` writes. A fresh run produces all of them — and on this dataset, a finite AUC.

Terms that flew by quickly — logits, softmax, ECE, seed — are all in [07-glossary.md](07-glossary.md).