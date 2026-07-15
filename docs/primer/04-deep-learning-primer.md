# How the neural networks work

**What you'll understand after reading this:** how a neural network turns a grayscale lens image into three probabilities ("no substructure", "CDM subhalos", "axion vortices" — the classes from [03-the-three-classes.md](03-the-three-classes.md)), what actually happens during training, the exact two architectures defined in [models.py](../../src/lensbench/models.py), why this project deliberately bets on the tiny one, and why every headline number in our results is reported as "mean ± std over seeds".

## From pixels to probabilities

To the computer, a lens image is just a grid of numbers — one brightness value per pixel, a single grayscale channel (that's the `in_ch=1` you'll see in the code). The classifier's whole job is a function: grid of numbers in, three probabilities out. Everything below is about how that function is built and tuned.

**Convolutions.** The workhorse is the *convolution*: take a tiny stencil of numbers (here 3×3, called a *filter* or *kernel*), slide it across the image, and at each position compute how strongly the local patch matches the stencil. The output is a new grid — a *feature map* — that lights up wherever the pattern occurs: an edge, a bright dot, a piece of arc. One convolutional layer applies dozens of different filters at once, producing dozens of feature maps.

A decent analogy: each filter is a flashlight that only illuminates one kind of texture. The analogy breaks in two ways: the flashlight's "pattern" isn't chosen by us — the numbers in the stencil are *learned* during training — and the output isn't on/off but a graded score at every pixel.

**Depth.** Stack convolutional layers and the patterns compound: layer one detects edges, layer two detects combinations of edges (curves, blobs), layer three detects combinations of those (arc segments with small distortions on them — exactly the substructure signal from [02-gravitational-lensing.md](02-gravitational-lensing.md)). Between layers sits a *ReLU*, a trivially simple operation that zeroes out negative values. It sounds pointless, but without such a nonlinearity, stacking layers would collapse into one big linear operation and depth would buy nothing.

**Pooling.** `MaxPool2d(2)` shrinks each feature map by a factor of two, keeping only the strongest response in each 2×2 patch. This throws away exact positions ("there's an arc-edge *around here*") and, because the image gets smaller at each stage, lets later filters effectively see larger chunks of the original image.

**The head.** After the convolutional stages, `AdaptiveAvgPool2d(1)` averages each feature map down to a single number — "how much of pattern #47 is in this image overall?" — leaving one summary vector (128 numbers for our compact model). A final `Linear` layer computes three weighted sums of that vector, one per class. Those three raw scores are called *logits*.

**Softmax.** Logits can be any numbers; probabilities must be positive and sum to 1. Softmax does the conversion:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Read it as: exponentiate each class's logit $z_i$ (making everything positive and amplifying gaps), then divide by the total so the three values sum to 1. Whether those probabilities can be *trusted* is a separate question — that's [05-trusting-the-model.md](05-trusting-the-model.md).

## Two supporting actors: BatchNorm and Dropout

**Batch normalization** (`nn.BatchNorm2d` in every `ConvBlock`) re-standardizes the signals flowing between layers — roughly, it grades each feature map on a curve so its values hover around a standard range instead of drifting arbitrarily large or small. Networks with BatchNorm train faster and tolerate a wider range of learning rates; without it, deep networks are finicky.

**Dropout** (`nn.Dropout(p_drop)`, default 0.2) randomly silences 20% of the values passing through it, fresh randomness every batch, during training only. It's like drilling a team where random members are absent each practice: no single feature can become indispensable, so the network learns redundant, robust evidence instead of memorizing quirks of the training set. The module docstring in [models.py](../../src/lensbench/models.py) flags why we care beyond regularization: "every model exposes a dropout layer for MC-dropout uncertainty" — leaving dropout switched *on* at prediction time turns the network into a cheap uncertainty estimator ([Gal & Ghahramani 2016](https://arxiv.org/abs/1506.02142)), which chapter 05 uses.

## How training works

Training is defined in `run_once()` in [train.py](../../src/lensbench/train.py). The network starts with random filter values and produces garbage. Training is the loop that makes it not-garbage.

**The loss: penalize confident wrong answers.** We need a single number measuring "how wrong was that prediction". That's the *cross-entropy loss* (`loss_fn = nn.CrossEntropyLoss()`): for each image, take the probability the model assigned to the *correct* class and score $-\log p_{\text{correct}}$. If the model says 0.9 for the right answer, the loss is small (≈0.1). If it says 0.1, the loss is large (≈2.3). If it says 0.001, the loss explodes (≈6.9). The key property: being *confidently* wrong is punished far more than hedging. This is exactly the incentive we want for a model whose probabilities we intend to take seriously later.

**Gradient descent.** The loss depends on the network's ~300k (or ~11M) adjustable numbers, its *parameters* or *weights*. Calculus gives us, for every single parameter, the direction to nudge it that reduces the loss — the *gradient*. Training repeats: compute loss, compute gradients, take a small step downhill. In the code that's four lines:

```python
opt.zero_grad()
loss = loss_fn(net(x), y)
loss.backward()
opt.step()
```

The mental picture is a hiker descending a foggy valley by always stepping downhill. Where the analogy breaks: the "valley" has 287,267 dimensions, and its shape shifts slightly at every step, because —

**Batches and epochs.** — we don't compute the loss on the whole dataset at once. The `DataLoader` (with `batch_size=128`, `shuffle=True`) hands the model 128 images at a time; each *batch* gives a noisy but cheap estimate of the downhill direction. One full pass through the training set is an *epoch*; the loop `for epoch in range(epochs)` defaults to 10, and we use 20–25 on real data.

**Learning rate.** How big is each step? That's the *learning rate*, `lr=3e-4` by default. Too large and the hiker overshoots and bounces around; too small and training takes forever or stalls in a mediocre spot.

**AdamW.** Plain gradient descent uses the same step size for every parameter. `torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)` is smarter: it tracks a running history of each parameter's gradients and adapts each one's effective step size — parameters with noisy, jumpy gradients get gentler steps, sluggish ones get bolder steps. The "W" is *weight decay*: a steady gentle pull of every parameter toward zero, which discourages the network from building elaborate weight patterns that only fit training noise.

**Cosine schedule.** `CosineAnnealingLR(opt, T_max=max(epochs, 1))`, stepped once per epoch via `sched.step()`, smoothly shrinks the learning rate from `3e-4` toward zero over the run, following a cosine curve. Intuition: take big strides early when you're far from anything good, then ease off so you settle *into* a minimum instead of skating across it — coarse focus, then fine focus.

When training finishes, `run_once()` evaluates on held-out data, fits a temperature scaler (chapter 05), and writes everything — accuracy, AUC, calibration error, `params`, `train_seconds`, `device` — into a report dict that `main()` saves as `report.json`. The cost numbers aren't an afterthought; they're a headline metric of the paper.

## The two architectures

Both live in [models.py](../../src/lensbench/models.py), built by `build_model(name, ...)`.

**CompactCNN — 287,267 parameters (~0.29M).** Three `ConvBlock`s, each one *two* rounds of (3×3 conv → BatchNorm → ReLU) followed by a MaxPool. The channel width doubles each block — 32 → 64 → 128 — so as spatial resolution halves, the pattern vocabulary grows. Then the head: global average pool, flatten, dropout, one `Linear(128, 3)`. That's the entire model. (The docstring says "~500k-parameter baseline"; the honest count from `param_count()` — which every report records — is just under 0.3M for the default width of 32.) It trains in minutes on a laptop.

**ResNet-18 — 11,171,779 parameters (~11.2M).** The standard torchvision ResNet-18, a well-tested workhorse architecture. Its signature trick is the *residual connection*: instead of each pair of layers computing a full replacement for its input, it computes a small *correction* that gets added to the input passed around it ("skip connection"). Think of editing a draft rather than rewriting it from scratch each round. This matters because in very deep plain networks, the downhill signal from the loss fades as it propagates back through many layers; the skip connections give gradients a highway. At 18 layers the trick is helpful rather than essential — its real payoff is letting ResNets grow to 50, 101, or 152 layers — but ResNet-18 inherits the family design.

We make exactly two modifications, both visible in `build_model`:

```python
m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
m.fc = nn.Sequential(nn.Dropout(p_drop), nn.Linear(m.fc.in_features, n_classes))
```

The first swaps the input layer from 3-channel (RGB photos) to our 1-channel grayscale images. The second replaces the final classifier layer with dropout + a 3-class linear layer — giving ResNet the same MC-dropout hook the compact model has. Note `weights=None`: no pretraining, both models start from scratch, so the comparison is fair.

## Why bet on the small model?

This is the core wager of the project, stated in the contribution paragraph of [PAPER_PLAN.md](../PAPER_PLAN.md): published classifiers for this task keep growing (transformers, masked-autoencoder pretraining — see [arXiv:2512.06642](https://arxiv.org/abs/2512.06642)), but papers rarely report *calibration* or *compute cost*. Our hypothesis: a ~0.3M-parameter model recovers most of the accuracy of an 11M-parameter one at a small fraction of the cost, and post-hoc calibration closes most of the remaining trust gap.

Why that would matter if true. First, **survey scale**: Rubin/LSST will produce candidate lenses by the hundred thousand, and a triage classifier will run constantly — a 40× parameter difference compounds into real money and energy. Second, **reproducibility**: every LensBench result is produced on consumer hardware (an Apple M4 laptop, 24 GB), so anyone can re-run the benchmark without a GPU cluster. Third, honesty: the plan file explicitly says the claim is a *hypothesis*, and if the big model wins decisively, the paper reports that instead — a negative result on this benchmark is still a publishable result, because nobody currently reports these numbers at all.

## Splits, seeds, and why every number gets error bars

**Train/validation split.** The model must be graded on images it never trained on, or accuracy is meaningless (you can't grade students on the exact worksheet they memorized). `run_once()` carves off `val_frac=0.15` — 15% of the data — with `random_split`, using a dedicated random generator seeded by `split_seed`.

**Two seeds, two jobs.** A *seed* initializes a pseudo-random number generator so "random" choices are exactly reproducible. `run_once()` separates two sources of randomness: `seed` (via `torch.manual_seed`) controls the model's random initial weights and the shuffling order of batches; `split_seed` controls *which* images land in the validation set. In a sweep, [sweep.py](../../src/lensbench/sweep.py) pins `split_seed = seeds[0]` for every run — so all models are graded on the identical validation images, and (bonus) their predicted probabilities can be averaged into a *deep ensemble* ([Lakshminarayanan et al. 2017](https://arxiv.org/abs/1612.01474); details in chapter 05).

**Why ≥3 seeds.** Train the same architecture on the same data with a different `seed` and you get a noticeably different model — different starting point, different batch order, different valley bottom. A single run's accuracy is one draw from a distribution, and single-run comparisons between two models can easily be luck. So `run_sweep()` trains each architecture across several seeds (default `[0, 1, 2]`; the plan calls for ≥3, ideally 5) and `_mean_std()` aggregates each metric.

**Reading "mean ± std".** "Accuracy 0.912 ± 0.006 over 3 seeds" means: the average across the three runs was 0.912, and the typical run-to-run spread was 0.006. When comparing two models, the gap between their means only means something if it's comfortably larger than these spreads — if compact scores 0.912 ± 0.006 and ResNet-18 scores 0.915 ± 0.008, the honest conclusion is "indistinguishable at this sample size", not "ResNet wins". That discipline is the whole reason the sweep exists.

## Where this leaves us

You now know what the networks compute and how they're fit. The next question is the one the paper actually hinges on: when the model says "92% axion", should you believe the 92? That's calibration, temperature scaling, MC dropout, and ensembles — [05-trusting-the-model.md](05-trusting-the-model.md). For a file-by-file tour of how all of this is wired together, see [06-code-walkthrough.md](06-code-walkthrough.md), and for quick definitions of any term above, [07-glossary.md](07-glossary.md).