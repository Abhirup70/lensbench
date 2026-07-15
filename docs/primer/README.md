# The LensBench Primer — dark matter, lensing, and what this code actually does

Everything you need to understand this project, assuming no physics or machine
learning background. Read the chapters in order; each one builds on the last.

## The whole story in one page

**The universe is mostly made of something we cannot see.** Galaxies spin too
fast, galaxy clusters hold together too well, and light bends around "empty"
regions of space — all of it points to about five times more invisible matter
than ordinary atoms. We call it **dark matter**, and after ~90 years we still
don't know what it is.

**Different candidates for dark matter disagree about small scales.** If dark
matter is made of heavy, slow particles (**cold dark matter**, CDM), it clumps
into halos containing thousands of smaller **sub-halos** — lumps within lumps.
If it's made of ultralight particles like **axions**, it behaves as a coherent
quantum wave on galactic scales, forming interference patterns and **vortices**
instead of point-like lumps. On the scale of whole galaxies both look the same;
the fingerprint that tells them apart is the **substructure** — the fine-grained
texture inside a galaxy's dark matter halo.

**Gravitational lensing lets us photograph that texture.** When a galaxy sits
almost exactly in front of a more distant one, its gravity — mostly dark matter
gravity — bends the background light into arcs and rings. Substructure inside
the lens perturbs those arcs in small, characteristic ways. Smooth halo →
smooth arcs. CDM sub-halos → lumpy perturbations. Axion vortices → wave-like
ones.

**The perturbations are too subtle to classify by eye, so we train neural
networks.** The [DeepLense](https://github.com/ML4SCI/DeepLense) project
simulates lensed images under three scenarios — `no_sub` (smooth), `cdm`
(sub-halos), `axion` (vortex) — and poses the question: given one noisy image,
which universe did it come from? With the Rubin Observatory (LSST) about to
deliver on the order of 100,000 lens candidates, this classification has to be
automated.

**LensBench asks two questions most published work skips:** how well do
*small, cheap* models do on this task (can you train them on a laptop, and run
them at survey scale)? And can you *trust their probabilities* — when the model
says "82% axion," is it right 82% of the time? That second property is called
**calibration**, and it's what makes a classifier useful for deciding which
candidates deserve scarce telescope time.

**The code in this repo** loads the images, trains a compact CNN and a
ResNet-18 baseline, measures accuracy, ranking quality (AUC), and calibration
(ECE), fixes calibration with temperature scaling, quantifies uncertainty with
MC dropout and deep ensembles, and sweeps everything over multiple random seeds
so results come with error bars. Every number lands in a JSON report so the
eventual paper's tables are regenerable from one command.

## Chapters

| # | Chapter | What it answers |
|---|---------|-----------------|
| 1 | [What is dark matter?](01-what-is-dark-matter.md) | Why we're sure it exists, what it might be, why substructure is the fingerprint |
| 2 | [Gravitational lensing](02-gravitational-lensing.md) | How gravity bends light into arcs, and why lensing photographs *all* mass |
| 3 | [The three classes](03-the-three-classes.md) | What `no_sub` / `cdm` / `axion` images are, how they're simulated, what's in a pixel |
| 4 | [How the neural networks work](04-deep-learning-primer.md) | From pixels to probabilities; our two architectures and why we bet on the small one |
| 5 | [Trusting the model](05-trusting-the-model.md) | Calibration, ECE, temperature scaling, MC dropout, deep ensembles — the heart of the paper |
| 6 | [The code, file by file](06-code-walkthrough.md) | A guided tour of every file in `src/lensbench/`, with the pipeline diagram |
| 7 | [Glossary](07-glossary.md) | Every term in the project, defined in plain words |

## Where this project is headed

The publication plan lives in [docs/PAPER_PLAN.md](../PAPER_PLAN.md): a 4-page
NeurIPS ML4PS workshop paper plus a JOSS software paper, then possibly a full
journal article. The annotated papers behind every claim are in
[docs/READING_LIST.md](../READING_LIST.md).
