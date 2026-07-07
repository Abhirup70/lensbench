# Paper plan

## Working title

*LensBench: How Far Do Compact, Calibrated Models Go on Dark Matter
Substructure Classification?*

## Contribution statement (the one-paragraph pitch)

Deep learning classifiers for dark matter substructure in strong lensing
images keep growing (transformers, masked-autoencoder pretraining), but
published work rarely reports **calibration** — whether the predicted
probabilities can be trusted, which matters if these classifiers are to
prioritize candidates from Rubin/LSST-scale surveys — or **compute cost**. We
present LensBench, an open-source system that benchmarks compact architectures
against heavyweight baselines on the public DeepLense datasets, measuring
accuracy, macro AUC, expected calibration error (before/after temperature
scaling), MC-dropout and deep-ensemble uncertainty, parameter count, and
wall-clock training cost on consumer hardware (Apple M4, 24 GB). We show
[expected: compact models recover most of the accuracy at a small fraction of
the cost, and post-hoc calibration closes most of the trust gap], and release
all code, configs, and a browser demo.

Honesty rule: the bracketed claim is a hypothesis. If results say otherwise,
the paper reports what we find — negative results about big models are still
publishable results.

## Experiment matrix

| Axis | Values |
|---|---|
| Datasets | DeepLense Model I (no_sub/cdm/axion); stretch: Model II/III variants |
| Models | compact CNN (~0.5M), ResNet-18 (~11M); stretch: small ViT, published MAE |
| UQ | none, temperature scaling, MC dropout, 5-model deep ensemble |
| Metrics | accuracy, macro AUC (OVR), ECE, NLL, params, train minutes, peak memory |
| Seeds | ≥3 per cell, report mean ± std |

## Venues and dates

1. **NeurIPS ML4PS workshop 2026** — https://ml4physicalsciences.github.io/ —
   deadline expected late Aug/early Sept 2026 (2025 edition: papers due early
   Sept). 4-page short paper. Primary target; check the site in early August.
2. **JOSS** (Journal of Open Source Software) — rolling submission, reviews
   the software itself. Submit once the repo has docs, tests, CI, and a tagged
   release. Model: the deeplenstronomy JOSS paper.
3. **arXiv preprint** (astro-ph.IM or cs.LG) — needs endorsement; ask the
   DeepLense/ML4SCI community or workshop contacts once we have a draft.
4. Later, full journal: *Machine Learning: Science and Technology* or
   *Astronomy and Computing*.

## Milestones

- **M1 (July):** full Model I dataset in hand; baselines reproduce published
  accuracy within a few points.
- **M2 (early Aug):** UQ study complete across the experiment matrix; figures
  (reliability diagrams, accuracy-vs-params Pareto plot).
- **M3 (mid Aug):** 4-page draft + polished repo + demo UI.
- **M4 (Sept):** ML4PS submission; JOSS submission.

## Risks

- Full dataset link requires hunting through ML4SCI channels → fallback:
  contact DeepLense mentors directly (they welcome community work), or use
  `deeplenstronomy` to simulate a comparable dataset ourselves.
- Results not novel enough → sharpen the calibration angle; nobody reports
  ECE on this benchmark.
- ML4PS deadline earlier than expected → M3 buffer exists; JOSS has no
  deadline.
