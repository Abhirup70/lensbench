# Reading list (in order)

Read 1–4 first; they define the problem and the exact benchmark we build on.
Skim the rest as needed while building. For each paper note: what task, what
model, what metrics, what's missing (calibration/efficiency is usually the gap
we fill).

## The benchmark we build on

1. **Deep Learning the Morphology of Dark Matter Substructure** — Alexander et
   al. 2020, [arXiv:1909.07346](https://arxiv.org/abs/1909.07346).
   The original paper defining the no_sub/cdm/axion classification task on
   simulated lenses. Our baseline numbers trace back to this.
2. **Decoding Dark Matter Substructure without Supervision** — Alexander et
   al. 2020, [arXiv:2008.12731](https://arxiv.org/abs/2008.12731).
   Unsupervised/anomaly-detection variant on the same simulations (the small
   `lenses.tgz` sample we ship comes from this line of work).
3. **Masked Autoencoder Pretraining on Strong-Lensing Images** — 2025,
   [arXiv:2512.06642](https://arxiv.org/abs/2512.06642).
   Current state of the art on the DeepLense classification benchmark; the
   main published system to compare against.
4. **DeepLense project repo** — [github.com/ML4SCI/DeepLense](https://github.com/ML4SCI/DeepLense).
   Prior GSoC implementations (transformers, equivariant networks, domain
   adaptation). Datasets are linked from the test instructions.

## Physics background (enough to write the intro honestly)

5. **The dark matter of gravitational lensing** — Massey, Kitching & Richard
   2010, [arXiv:1001.1739](https://arxiv.org/abs/1001.1739). Review of how
   lensing probes dark matter.
6. **A History of Dark Matter** — Bertone & Hooper 2016,
   [arXiv:1605.04909](https://arxiv.org/abs/1605.04909). Why substructure
   discriminates between dark matter models.

## Where the field is going (for the intro/related-work sections)

7. **Mining for Dark Matter Substructure** — Brehmer, Mishra-Sharma et al.
   2019, [arXiv:1909.02005](https://arxiv.org/abs/1909.02005).
   Simulation-based inference on lenses; the methodological north star.
8. **The frontier of simulation-based inference** — Cranmer, Brehmer & Louppe
   2020, [arXiv:1911.01429](https://arxiv.org/abs/1911.01429). The SBI review
   everyone cites.
9. **LSST Strong Lensing Dark Matter Sensitivity with Neural Ratio
   Estimators** — 2026, [arXiv:2604.07438](https://arxiv.org/abs/2604.07438).
   Why tools for the Rubin/LSST lens flood matter right now.
10. **Detection of a dark matter subhalo in PJ011646** — 2026,
    [arXiv:2605.21212](https://arxiv.org/abs/2605.21212). Real-data payoff of
    this entire program.

## Methods we use (cite in the UQ section)

11. **On Calibration of Modern Neural Networks** — Guo et al. 2017,
    [arXiv:1706.04599](https://arxiv.org/abs/1706.04599). ECE + temperature
    scaling.
12. **Simple and Scalable Predictive Uncertainty Estimation using Deep
    Ensembles** — Lakshminarayanan et al. 2017,
    [arXiv:1612.01474](https://arxiv.org/abs/1612.01474).
13. **Dropout as a Bayesian Approximation** — Gal & Ghahramani 2016,
    [arXiv:1506.02142](https://arxiv.org/abs/1506.02142). MC dropout.

## Publication models to imitate

14. **deeplenstronomy** — JOSS 2021,
    [doi:10.21105/joss.02854](https://joss.theoj.org/papers/10.21105/joss.02854).
    Example of a small, well-scoped lensing software paper accepted at JOSS —
    the template for our software submission.
