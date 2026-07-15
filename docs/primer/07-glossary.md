# Glossary

**What you'll understand after reading this:** every piece of jargon this project throws at you — physics, astronomy, and machine learning — each defined in plain language, with pointers to the exact file where the term shows up in code and to the sibling chapter that explains it in depth. Use this as a lookup table while reading the other chapters or the source.

## A–C

**AUC (macro, one-vs-rest)** — "Area Under the ROC Curve," a score for how well the model ranks examples: 1.0 is perfect separation, 0.5 is a coin flip. With three classes, we compute one AUC per class treating it as "this class vs. everything else" (one-vs-rest), then average the three equally (macro). Computed in [metrics.py](../../src/lensbench/metrics.py) via `roc_auc_score(..., multi_class="ovr", average="macro")`.

**Axion** — a hypothetical extremely light particle, originally invented to fix a puzzle in nuclear physics, that could also be the dark matter. In its ultralight variants (the kind modeled here) it is so light it behaves like a wave on galactic scales, producing interference patterns instead of discrete clumps — the third class in this project (see [03-the-three-classes.md](03-the-three-classes.md)). No axion has ever been detected; this is live, unsettled physics.

**Baryon** — physicists' word for ordinary matter: protons, neutrons, and the atoms built from them. Dark matter is non-baryonic — not made of any of this — a conclusion forced by observation, not by definition: the CMB pattern and the primordial abundances of the light elements cap how much baryonic matter can exist, far below the total.

**BatchNorm (batch normalization)** — a neural-network layer that rescales its inputs to a standard range using statistics of the current batch, which makes training faster and more stable. Used in every `ConvBlock` in [models.py](../../src/lensbench/models.py); note that `mc_dropout_probs` deliberately keeps BatchNorm frozen while re-enabling dropout.

**Calibration** — whether the model's confidence matches reality: predictions made with 90% confidence should be right about 90% of the time. This project's central theme; see [05-trusting-the-model.md](05-trusting-the-model.md), measured by ECE and repaired by temperature scaling in [metrics.py](../../src/lensbench/metrics.py).

**CDM (cold dark matter)** — the standard picture: dark matter as heavy, slow-moving ("cold") particles that clump gravitationally into halos containing thousands of smaller subhalos. The `cdm` class shows the grainy, point-like distortions those subhalos leave on a lensed arc (see [01-what-is-dark-matter.md](01-what-is-dark-matter.md)).

**Checkpoint** — a snapshot of a trained model's weights saved to disk. [train.py](../../src/lensbench/train.py) writes one with `torch.save(model.state_dict(), args.out / "model.pt")`.

**CMB (cosmic microwave background)** — the faint leftover glow of the universe from when it was about 380,000 years old. The pattern of hot and cold patches in it is one of the strongest pieces of evidence that dark matter exists ([01-what-is-dark-matter.md](01-what-is-dark-matter.md)).

**Convolution** — the core operation of a CNN: a small filter (say 3×3 numbers) slides across the image and reports how strongly each patch matches its pattern, like dragging a stencil over the picture. The analogy breaks down in that the network *learns* the stencils rather than being handed them. `nn.Conv2d` in [models.py](../../src/lensbench/models.py).

**Cross-entropy** — the training loss for classification: it heavily punishes assigning low probability to the true class. It is `nn.CrossEntropyLoss()` in [train.py](../../src/lensbench/train.py), and mathematically it is the NLL of the softmaxed logits.

## D–F

**Dark matter halo** — see **Halo / subhalo**.

**Deep ensemble** — train the same architecture several times with different random seeds and average their predicted probabilities; disagreement between members signals uncertainty. Implemented in [sweep.py](../../src/lensbench/sweep.py) (probabilities averaged on a shared validation split), following Lakshminarayanan et al. ([arXiv:1612.01474](https://arxiv.org/abs/1612.01474)).

**DeepLense** — see **GSoC / ML4SCI / DeepLense**.

**Dropout** — randomly zeroing a fraction of a layer's outputs during training so the network cannot lean on any single pathway, which reduces overfitting. Every model in [models.py](../../src/lensbench/models.py) exposes `nn.Dropout(p_drop)` (default 0.2), partly so it can be reused for MC dropout.

**ECE (expected calibration error)** — sort predictions into confidence bins, and in each bin measure the gap between average confidence and actual accuracy; the weighted average of those gaps is the ECE, with 0 being perfectly calibrated. Implemented as `ece()` in [metrics.py](../../src/lensbench/metrics.py) with 15 equal-width bins on the top-label confidence, following Guo et al. ([arXiv:1706.04599](https://arxiv.org/abs/1706.04599)).

**Einstein radius / Einstein ring** — when a background galaxy, a foreground lensing galaxy, and the observer line up, the background light is smeared into a ring; its angular radius $\theta_E$ (the Einstein radius) sets the size scale of every image in the dataset. See [02-gravitational-lensing.md](02-gravitational-lensing.md); the synthetic stand-in data in [data.py](../../src/lensbench/data.py) literally draws a "smooth Einstein-ring arc."

**Epoch** — one complete pass through the training set. The `--epochs` flag and the `for epoch in range(epochs)` loop in [train.py](../../src/lensbench/train.py).

**Feature map** — the grid of activations a convolutional layer outputs: one "map" per learned filter, showing where in the image that filter's pattern fired. The stack `self.features` in `CompactCNN` produces them.

**Fuzzy dark matter** — dark matter made of particles so light that their quantum wavelength spans the core of a galaxy, making the whole halo behave like a standing wave. Closely related to the axion class here; theoretically attractive, observationally unconfirmed.

## G–L

**Gradient descent** — the learning algorithm: compute how the loss would change if each weight nudged up or down (the gradient), then step every weight slightly downhill; repeat millions of times. [train.py](../../src/lensbench/train.py) uses AdamW, an adaptive refinement of this idea (see [04-deep-learning-primer.md](04-deep-learning-primer.md)).

**GSoC / ML4SCI / DeepLense** — Google Summer of Code is a funded open-source program; ML4SCI (Machine Learning for Science) is a participating organization; DeepLense is its project applying ML to strong-lensing dark matter searches. LensBench builds on DeepLense's datasets and baselines ([github.com/ML4SCI/DeepLense](https://github.com/ML4SCI/DeepLense), item 4 in [READING_LIST.md](../READING_LIST.md)).

**Halo / subhalo** — a halo is the enormous invisible cloud of dark matter enveloping a galaxy, far larger than the visible stars; subhalos are smaller dark clumps orbiting inside it, like moons around a planet — except halos are diffuse overlapping clouds, not solid bodies. Subhalos are the "substructure" this whole project is about.

**Hyperparameter** — a knob you set rather than a value the model learns: learning rate, batch size, epochs, dropout probability. They appear as CLI flags (`--lr`, `--batch-size`, ...) in [train.py](../../src/lensbench/train.py).

**LBFGS** — a classical optimization algorithm that uses curvature information to converge in few steps; overkill for training a network but ideal for tiny problems. `TemperatureScaler.fit` in [metrics.py](../../src/lensbench/metrics.py) uses `torch.optim.LBFGS` because it is fitting exactly one number.

**lenstronomy** — a standard open-source Python package for simulating and modeling strong gravitational lenses; its wrapper `deeplenstronomy` is the JOSS paper we imitate (item 14 in [READING_LIST.md](../READING_LIST.md)) and the fallback plan for simulating a comparable dataset ourselves. LensBench consumes pre-simulated images but does not run a simulator itself.

**Logits** — the raw, unnormalized scores a network outputs, one per class, before any conversion to probabilities. Gathered by `collect_logits` in [metrics.py](../../src/lensbench/metrics.py); temperature scaling operates directly on them.

**LSST / Rubin** — the Vera C. Rubin Observatory's Legacy Survey of Space and Time, which is expected to discover strong lenses by the tens of thousands — the flood that makes automated, calibrated classifiers worth building ([arXiv:2604.07438](https://arxiv.org/abs/2604.07438)).

## M–R

**Macro average** — average a per-class metric giving every class equal weight regardless of how many examples it has, so a rare class counts as much as a common one. The `average="macro"` argument in [metrics.py](../../src/lensbench/metrics.py).

**MC dropout (Monte Carlo dropout)** — keep dropout switched on at test time, run the same input through the network many times, and average the differing predictions; the spread approximates the model's uncertainty ([arXiv:1506.02142](https://arxiv.org/abs/1506.02142)). Implemented as `mc_dropout_probs` in [metrics.py](../../src/lensbench/metrics.py) with 20 passes by default.

**MPS (Metal Performance Shaders)** — Apple's GPU backend for PyTorch on M-series Macs. `get_device` in [train.py](../../src/lensbench/train.py) prefers it, and `summarize` in [metrics.py](../../src/lensbench/metrics.py) warns that non-finite logits can mean "an MPS numerical issue — rerun on cpu/cuda."

**NLL (negative log-likelihood)** — the average of $-\log p$ where $p$ is the probability the model gave the true class; low is good, and confidently wrong answers are punished brutally, which makes it a "proper" score for calibration. `nll()` in [metrics.py](../../src/lensbench/metrics.py) (with a `clamp_min(1e-12)` to avoid $\log 0$).

**Overfitting** — the model memorizes the training images instead of learning generalizable patterns, so training accuracy climbs while validation accuracy stalls or drops. Countered here by dropout, weight decay, and small models (see [04-deep-learning-primer.md](04-deep-learning-primer.md)).

**PSF (point spread function)** — the blur a telescope stamps onto every point of light; even a perfect star appears as a small smudge. Simulated lens images include a PSF, and mismatches between simulated and real PSFs are part of the sim-to-real gap.

**ROC curve** — a plot of true-positive rate against false-positive rate as you slide the decision threshold from strict to lenient; the area under it is the AUC.

## S–Z

**Seed** — a number that initializes the random-number generators so a "random" run is exactly repeatable. `run_once` in [train.py](../../src/lensbench/train.py) distinguishes `seed` (weight initialization and shuffling) from `split_seed` (which images land in validation) — pinning the latter across seeds is what makes deep ensembles comparable.

**SNR (signal-to-noise ratio)** — how strong the astrophysical signal is relative to random noise in the image; at low SNR the faint fingerprints of substructure drown in the static.

**Softmax** — converts logits into probabilities that sum to 1 by exponentiating each score and dividing by the total, so the biggest logit dominates but nothing hits exactly 0 or 1. Used throughout [metrics.py](../../src/lensbench/metrics.py) as `.softmax(1)`.

**Strong vs. weak lensing** — strong lensing bends light enough to make rings, arcs, and multiple images of a single source (what this project uses); weak lensing only slightly stretches galaxy shapes and is detected statistically across millions of them ([arXiv:1001.1739](https://arxiv.org/abs/1001.1739); [02-gravitational-lensing.md](02-gravitational-lensing.md)).

**Substructure** — the small-scale texture of dark matter inside a halo: discrete subhalos in CDM, wave-like interference in axion models, or none in the smooth `no_sub` class. Its morphology is exactly what the classifier reads off the lensed arcs ([03-the-three-classes.md](03-the-three-classes.md), [arXiv:1909.07346](https://arxiv.org/abs/1909.07346)).

**Temperature scaling** — post-hoc calibration: divide all logits by a single learned scalar $T$ before softmax; $T > 1$ softens overconfident probabilities without changing which class wins, so accuracy is untouched. `TemperatureScaler` in [metrics.py](../../src/lensbench/metrics.py), fit on validation logits per Guo et al. ([arXiv:1706.04599](https://arxiv.org/abs/1706.04599)).

**Tensor** — PyTorch's multi-dimensional array, the universal data container: a batch of lens images is a 4-D tensor of shape (batch, channels, height, width).

**Train/val/test split** — partitioning the data so the model learns on one part (train), you tune and calibrate on a second it never trained on (validation), and you report final numbers on a third touched only once (test). [train.py](../../src/lensbench/train.py) carves out `val_frac` (default 15%) with `random_split`; a genuinely held-out test set must stay untouched until the very end.

**Vortex** — in wave-like (axion/superfluid) dark matter, the halo can host quantized whirlpools — line-shaped defects where the field circulates and its density drops to zero — which would add distinctive features to the lensing signal. These are theoretical predictions; nobody has observed one.

**WIMP (Weakly Interacting Massive Particle)** — the classic heavy CDM candidate, hunted for decades in underground detectors without a confirmed detection — a null-result streak that is part of why lighter alternatives like axions now get serious attention ([arXiv:1605.04909](https://arxiv.org/abs/1605.04909)).