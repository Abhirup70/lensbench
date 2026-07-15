# Uncertainty and calibration: can you trust a probability?

**What you'll understand after reading this:** why a classifier's "82% axion" is only useful if 82% actually *means* 82%, how LensBench measures that honesty (expected calibration error), and the three tools the code uses to improve or expose uncertainty — temperature scaling, MC dropout, and deep ensembles — each tied to the exact function in [metrics.py](../../src/lensbench/metrics.py) or [sweep.py](../../src/lensbench/sweep.py) that implements it. You'll also learn the difference between accuracy, AUC, and NLL, why one real run scored 0.53 accuracy but 0.88 AUC at the same time, and why a silent NaN in a report file was the most dangerous bug in the project.

## A night of telescope time hangs on one number

Here is the scenario this whole chapter exists for. The Rubin Observatory's LSST survey is expected to deliver on the order of 100,000 strong lens candidates. Nobody can point a big telescope at all of them, so a committee ranks them, and follow-up nights go to the most promising few.

Now suppose your classifier looks at one candidate and says "82% probability this lens shows axion-style substructure" (see [03-the-three-classes.md](03-the-three-classes.md) for what that would mean physically — a hint about the identity of dark matter itself). Should the committee spend a night on it?

Only if 82% *means* 82%. If the model says "82%" on a thousand candidates and is right on 820 of them, the number is a genuine decision-making tool. If it's right on only 500 of them, the "82%" is decoration — and the committee just burned telescope nights on a machine's misplaced swagger. This property — probabilities that match real-world frequencies — is called **calibration**.

## Calibration: when probabilities mean what they say

A useful analogy is a weather forecaster. Take every day the forecaster said "80% chance of rain." If it rained on roughly 80% of those days, the forecaster is calibrated. Note that calibration is separate from accuracy: a forecaster who says "50%" every single day in a city where it rains half the time is perfectly calibrated and perfectly useless.

Where the analogy breaks down: the forecaster gets graded against real weather, every day, forever. Our classifier gets graded against *simulated* lenses. Even a perfectly calibrated LensBench model is calibrated with respect to the simulator's universe, and the sim-to-real gap — how much real telescope images differ from the training simulations — is an honest, unsolved problem for this entire field.

Why does this need fixing at all? Because modern neural networks are *systematically overconfident*. Guo et al. ([arXiv:1706.04599](https://arxiv.org/abs/1706.04599)) showed that as networks got deeper and more accurate through the 2010s, their confidence estimates got *worse*: a network might be right 70% of the time while routinely announcing 95% confidence. Accuracy improved; honesty degraded. That paper is the source of both the metric and the fix described next.

## Measuring it: `ece()`, line by line

**Expected Calibration Error (ECE)** turns "is the model honest?" into a single number. Here is the entire implementation from [metrics.py](../../src/lensbench/metrics.py):

```python
def ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """Expected calibration error, top-label, equal-width confidence bins."""
    conf, pred = probs.max(1)
    correct = pred.eq(labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    out = torch.tensor(0.0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.float().mean() * (correct[m].mean() - conf[m].mean()).abs()
    return float(out)
```

In plain English, line by line:

- `conf, pred = probs.max(1)` — for each image, take the *highest* probability in its row. That probability is the confidence (`conf`), and the class it belongs to is the prediction (`pred`). This is the "top-label" part: we only audit the model's favorite answer, not its full distribution.
- `correct = pred.eq(labels).float()` — a 1.0 for every image the model got right, 0.0 for every miss.
- `edges = torch.linspace(0, 1, n_bins + 1)` — 16 evenly spaced edges from 0 to 1, forming **15 equal-width bins**: (0, 0.067], (0.067, 0.133], … (0.933, 1.0].
- The loop drops every prediction into the bin its confidence falls in (`conf > lo` and `conf <= hi`). For each non-empty bin it computes two things: the *actual* accuracy in that bin (`correct[m].mean()`) and the *average claimed* confidence (`conf[m].mean()`). The absolute gap between them is that bin's dishonesty.
- Each bin's gap is weighted by `m.float().mean()` — the fraction of all predictions that landed in it — so a huge gap in a bin containing three images barely moves the total.

The result is a weighted average gap:

$$\mathrm{ECE} = \sum_{b} \frac{n_b}{N}\,\bigl|\,\mathrm{acc}(b) - \mathrm{conf}(b)\,\bigr|$$

where $n_b$ is the number of predictions in bin $b$, $N$ is the total, $\mathrm{acc}(b)$ is how often the model was right in that bin, and $\mathrm{conf}(b)$ is how confident it claimed to be. ECE = 0 means every confidence level is honest; ECE = 0.25 means confidences are off by 25 percentage points on average. Weighted.

## The cheapest fix: temperature scaling

Recall from [04-deep-learning-primer.md](04-deep-learning-primer.md) that the network's raw outputs are **logits** — unnormalized scores, one per class — which softmax converts to probabilities. Temperature scaling divides every logit by a single learned scalar $T$ before the softmax. That's the entire method.

If $T > 1$, all logits shrink toward zero, the softmax output flattens, and confident predictions become less confident — it *softens* overconfidence. If $T < 1$, it sharpens an underconfident model. The `TemperatureScaler` class in [metrics.py](../../src/lensbench/metrics.py) stores $\log T$ as its one parameter (so $T = e^{\log T}$ is always positive, starting at $T=1$) and fits it in `fit()` by minimizing cross-entropy loss — the same loss used in training — on *validation* logits, using LBFGS, a classical optimizer that's ideal for a one-parameter problem and converges in a handful of steps.

The key insight: dividing every logit by the same positive number **never changes which logit is largest**. The winning class is identical before and after; only the confidence attached to it changes. Temperature scaling can make a model honest, but it cannot make it right.

A real run in this repo shows exactly that. (The `runs/` folder is not in git — these are local outputs; rerun the commands in the README to regenerate them.) In `runs/smoke-synthetic/report.json`, a 3-class smoke test collapsed to predicting "axion" for everything (accuracy 0.378 — barely above chance) while shouting high confidence: ECE was 0.587. Fitting the temperature gave $T = 10.86$ — an enormous flattening — and ECE dropped to 0.043. Accuracy stayed 0.378. The model didn't get smarter; it learned to say "honestly, I'm guessing." That is still valuable: a committee can act on "I'm guessing." And the knob turns both ways — `runs/lenses-sample-compact/report.json` fitted $T = 0.78$, *sharpening* a model that was underconfident.

The limitation: it's one global knob. If the model is overconfident on axion lenses but underconfident on CDM ones, a single $T$ cannot fix both patterns at once.

## MC dropout: ask the same network twenty times

Dropout (see [04-deep-learning-primer.md](04-deep-learning-primer.md)) randomly silences a fraction of neurons during training, and is normally switched off at test time. **Monte Carlo (MC) dropout** deliberately leaves it *on* at test time and runs many forward passes: each pass silences a different random subset of neurons, so each pass gives slightly different probabilities. Gal & Ghahramani ([arXiv:1506.02142](https://arxiv.org/abs/1506.02142)) showed that averaging those passes approximates Bayesian uncertainty — a principled "how unsure is the model" — almost for free.

The analogy: ask one expert the same question twenty times while randomly covering different parts of their notes. If the answer never wavers, they know it cold; if it swings around, they were never sure. Where the analogy breaks: all twenty answers come from the *same* trained brain, so shared blind spots go undetected — MC dropout tends to *under*estimate uncertainty.

The implementation is `mc_dropout_probs()` in [metrics.py](../../src/lensbench/metrics.py). Note one subtle, important line pair: it calls `model.eval()` first, then walks the modules and flips **only** `nn.Dropout` layers back to train mode. This keeps BatchNorm frozen. BatchNorm layers behave differently in train mode — they recompute normalization statistics from whatever batch they're given — which would make predictions depend on batch composition and inject noise that has nothing to do with model uncertainty. We want randomness from dropout *only*. The function then runs `passes=20` full passes over the data, converts each pass's logits to probabilities with `softmax`, and averages the twenty probability matrices.

## Deep ensembles: ask five networks once each

The stronger (and pricier) approach, from Lakshminarayanan et al. ([arXiv:1612.01474](https://arxiv.org/abs/1612.01474)): train the *same architecture* several times from different random seeds — different weight initializations, different data shuffling — and average their predicted probabilities. Now the disagreement comes from genuinely different trained models, not one model with holes poked in it. Deep ensembles are the empirical gold standard for uncertainty; their cost is training everything $k$ times.

This is what [sweep.py](../../src/lensbench/sweep.py) automates: for each architecture it loops over seeds, collects each member's `logits.softmax(1)` matrix, stacks them, averages, and scores the average with `summarize_probs()` (which exists precisely because an ensemble has no single logit tensor left to temperature-scale — you can only score its averaged probabilities).

One line in `run_sweep()` encodes a bug we actually hit and fixed:

```python
# Pin the val split across all seeds so ensemble members predict on the same
# examples; only model init and shuffling vary with `seed`.
split_seed = seeds[0]
```

Originally, the seed controlled *everything* — including which 15% of images became the validation set. So member A's probability matrix row 12 described one image, and member B's row 12 described a *different* image. Averaging them row-by-row produced numbers that corresponded to no image at all, scored against the wrong labels — and, worse, images in one member's validation set had been *trained on* by other members, leaking answers into the ensemble's exam. The fix, in `run_once()` in [train.py](../../src/lensbench/train.py): a separate `split_seed`, pinned to `seeds[0]` for every member, so the train/validation partition is identical across the ensemble and only initialization and shuffling vary.

## Three scores, three questions: accuracy, AUC, NLL

`summarize_probs()` reports several metrics because each answers a different question:

- **Accuracy** — how often is the top prediction right? Simple, but it depends entirely on where the decision boundary falls.
- **Macro one-vs-rest AUC** — a *ranking* score. For each class, treat the problem as "this class vs. everything else" and ask: if I pick a random true positive and a random true negative, how often does the model give the positive a higher score? Average over classes ("macro"). It ignores thresholds completely; 1.0 is perfect ranking, 0.5 is coin-flipping.
- **NLL (negative log-likelihood)** — implemented in `nll()`: take the probability the model assigned to the *true* class and average $-\log p$. It's a **proper score**: the only way to minimize it in expectation is to report your true beliefs, and it punishes confident wrongness brutally ($-\log$ of a tiny probability is huge). The `clamp_min(1e-12)` guards against $\log 0$.

Why you need more than one: look at `runs/auc-fix-check/report.json`, a real 2-class run from this repo. Accuracy: **0.53** — barely better than a coin flip. AUC: **0.88** — excellent ranking. How can both be true? The confusion matrix explains it: the model labeled almost everything "sub" (697 of 769 no-substructure lenses misclassified). Its probability *ordering* was good — genuinely substructured lenses got higher scores than empty ones — but the scores were shifted so far up that nearly everything crossed the 50% line. The information is in the model; the calibration isn't. Fittingly, the ECE was 0.256 and the fitted temperature was 2.68 — a large softening, confirming severe overconfidence. Accuracy alone would call this model junk; AUC alone would call it great; together they diagnose exactly what's wrong.

## When the metric itself lies: the NaN-AUC bug

The original `summarize()` wrapped the AUC computation in a bare `try/except ValueError` that quietly substituted `NaN`. Then a run on Apple's MPS backend produced non-finite logits, scikit-learn refused to compute AUC, the exception was swallowed — and `"macro_auc_ovr": NaN` was written into `runs/lenses-sample-compact/report.json` alongside perfectly normal-looking accuracy and ECE numbers, with no error, no warning, nothing.

For ordinary software that's a bug. For a *benchmark* — a project whose entire product is trustworthy numbers, and whose novelty pitch is "nobody else reports calibration on this task" — a silently wrong number is worse than a crash. A crash gets fixed; a silent NaN gets copy-pasted into a results table and, eventually, a paper. The fix (commit `fb6ac8b`) made the failure loud and principled: `summarize()` now emits an explicit `RuntimeWarning` when validation logits are non-finite (naming the likely causes: diverged training or an MPS numerical issue), `summarize_probs()` reports NaN only when AUC is *genuinely* undefined — a single class present, or non-finite inputs — and `_mean_std()` in [sweep.py](../../src/lensbench/sweep.py) drops NaNs from aggregates while recording `n`, so the results table shows how many seeds actually produced valid numbers.

## Where this leaves you

The honest summary: temperature scaling makes confidences truthful without changing decisions; MC dropout and deep ensembles estimate how much the model *could* have believed otherwise; ECE audits the whole arrangement; and AUC/NLL catch failure modes accuracy can't see. All of it, though, is calibration against simulations — whether it survives contact with real LSST images is exactly the open question the field (and this project) still has to answer. For how these pieces wire together into the training pipeline, continue to [06-code-walkthrough.md](06-code-walkthrough.md); unfamiliar terms are collected in [07-glossary.md](07-glossary.md).