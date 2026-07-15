# The DeepLense problem: three flavors of substructure

**What you'll understand after reading this:** the exact machine-learning task this project tackles — given one grayscale picture of a gravitationally lensed galaxy, decide which of three dark matter scenarios produced it — plus what each of the three classes physically means, why the images have to be simulated rather than real, what is literally inside one image file, and how the small two-class sample already sitting in `data/` fits in.

## The benchmark: one image, three possible universes

The task comes from **DeepLense**, a project under ML4SCI (Machine Learning for Science), and was defined in Alexander et al. 2020, [arXiv:1909.07346](https://arxiv.org/abs/1909.07346). The setup: you are shown a single-channel (grayscale) simulated image of a strong gravitational lens — a background galaxy smeared into arcs by the gravity of a foreground galaxy, as described in [02-gravitational-lensing.md](02-gravitational-lensing.md). You must classify it into one of three classes: `no_sub`, `cdm`, or `axion`.

Why is this a sensible physics question? Because, as [01-what-is-dark-matter.md](01-what-is-dark-matter.md) explains, competing dark matter theories agree about big structures but disagree about *small-scale clumpiness* — how lumpy a dark matter halo is inside. That lumpiness ("substructure") leaves faint fingerprints in the distorted image, and a lensed arc is one of the very few places those fingerprints are directly visible. The three classes are three different answers to "what is the halo made of?", and the classifier's job is to read the answer off the picture.

## Class `no_sub`: the smooth null hypothesis

Here the lensing halo is modeled as one perfectly smooth blob of mass — no lumps at all. The background galaxy still gets bent into an arc or ring, but the distortion is clean and regular, degraded only by the noise and blur added at the end of the simulation.

This is the *null hypothesis*: the boring baseline you compare everything against, like the placebo group in a drug trial. A classifier that can't reliably tell `no_sub` from the other two isn't detecting substructure at all.

## Class `cdm`: a halo full of gravel

Cold dark matter (CDM) — relatively heavy, slow-moving particles — predicts that halos grow by swallowing smaller halos, and the leftovers survive as thousands of *sub-halos* orbiting inside the big one. In this simulation class, those sub-halos are modeled as **point masses sprinkled through the halo**: each one is a tiny extra lens sitting on top of the main lens.

The visual effect: wherever a sub-halo happens to sit near the bright arc, it locally re-bends the light. The arc picks up small kinks, pinches, and brightness wiggles at scattered spots. A useful analogy is raindrops on a car windshield — each drop is a small lens that locally warps the scene behind it, at random positions. The analogy breaks in two ways: a raindrop bends light by refraction through water, while a sub-halo bends it by gravity alone; and you can see the raindrop itself, whereas the sub-halo is invisible — only its distortion shows.

## Class `axion`: quantum whirlpools

The third class assumes dark matter is an **ultralight axion-like particle** — a particle so absurdly light that its quantum wavelength stretches over astronomical distances. At that point the halo stops behaving like a swarm of individual particles and behaves like one coherent quantum wave, similar to a superfluid (a fluid that flows with zero friction, like ultra-cold liquid helium).

Coherent quantum fluids have a strange property: they cannot rotate smoothly. If the halo has any net rotation, the fluid organizes it into **vortices** — thin, line-like defects, the quantum version of whirlpools in draining water. In the simulations these vortices are extended, filament-shaped concentrations of mass threading the halo. Their lensing signature is therefore *coherent and elongated*: instead of the scattered point-like blips of `cdm`, the arc is perturbed along stretched, string-like features. Where the whirlpool analogy breaks: nothing is visibly swirling — the "fluid" is invisible dark matter, and the only observable is the extra gravity concentrated along the vortex line.

Honesty note: this class rests on genuinely unsettled physics. Whether dark matter is ultralight, and whether such vortices would form with enough mass to lens detectably, are open research questions. The `axion` class encodes one theoretically motivated scenario, not an established prediction — the benchmark asks "*if* the universe looked like this, could you tell?"

## Why simulations — and how these were made

You cannot get training labels from the real sky. A handful of individual sub-halos have been laboriously detected in intensively studied lenses, but for real lensed galaxies in general nobody knows which contain CDM sub-halos versus vortices versus nothing — *that is precisely the question this whole research program is trying to answer*. The only way to get images with known ground truth is to build a universe where you set the truth by hand: simulate.

The dataset this project targets — DeepLense "Model I" — is generated with **lenstronomy**, an open-source Python package that does the gravitational-lensing ray-tracing (it computes where each light ray from the background galaxy ends up after being bent). The generation scripts live in the DeepLenseSim repo ([github.com/mwt5345/DeepLenseSim](https://github.com/mwt5345/DeepLenseSim)) — one script per class: `sim_no_sub.py`, `sim_cdm.py`, `sim_axion.py`. Each renders a lensed galaxy with the corresponding substructure recipe, then degrades it to look telescope-like. The full Model I set has 30,000 training images plus 5,000 test images *per class*, distributed as Google Drive archives — see the docstring in [download_data.py](../../scripts/download_data.py) for the file ids and the known Drive-quota gotcha.

## What's actually in one image

Each Model I image is a **150×150 pixel, single-channel** array — one brightness number per pixel, no color. Two pieces of realism are baked in:

**PSF (point spread function).** No telescope is perfectly sharp: a single point of light in the sky lands on the detector as a small smeared blob, and the PSF is the shape of that blob. These simulations use a *Gaussian* PSF, meaning the blob has a bell-curve profile — the whole image is effectively viewed through a slightly out-of-focus camera. This matters for us because the PSF sets the smallest substructure wiggle that can survive into the image.

**SNR ≈ 25 (signal-to-noise ratio).** SNR measures how bright the thing you care about is relative to the random pixel noise on top of it — like how loudly someone is speaking relative to crowd noise around you. An SNR of about 25 means the lensed arc is roughly 25 times stronger than the noise: clearly visible, but faint substructure fingerprints can still drown.

## The honest caveat: a simulator is not the sky

A classifier trained on simulations learns *everything* about those simulations — the physics, but also the rendering choices: the source-galaxy model, the exact PSF, the noise recipe. If real telescope images differ in any of those (they do), performance on real data can drop badly. This is the **sim-to-real gap**, and it is the standing caveat over the entire DeepLense line of work.

This project does not claim to close that gap. LensBench measures **in-distribution performance**: train on the simulator, test on held-out images from the *same* simulator. That is the honest scope of every number in [README.md](../../README.md), and it's why the calibration and uncertainty work in [05-trusting-the-model.md](05-trusting-the-model.md) matters — a model that at least knows when it's unsure is a prerequisite for ever pointing one at real sky.

## The small two-class sample already in `data/`

Before wrestling with the multi-gigabyte Model I download, the repo ships a wiring-test dataset from a sibling line of DeepLense work — the unsupervised/anomaly-detection paper, Alexander et al. 2020, [arXiv:2008.12731](https://arxiv.org/abs/2008.12731). `fetch_lenses_sample()` in [download_data.py](../../scripts/download_data.py) pulls `lenses.tgz` straight from the ML4SCI GSoC GitHub repo and extracts it into `data/lenses-sample`. On disk you get:

```
data/lenses-sample/lenses/
  no_sub/   5,000 grayscale 150×150 JPEGs
  sub/      5,000 grayscale 150×150 JPEGs
```

Note it is **two** classes, not three: `sub` just means "has substructure," collapsing the cdm-vs-axion distinction. It exists to prove the pipeline runs on real DeepLense-style images, not to produce headline results.

The loader that consumes it, `LensImageFolder` in [data.py](../../src/lensbench/data.py), is deliberately generic. Its contract, straight from the docstring: `root/<class_name>/**/*.{npy,jpg,png}, one single-channel image per file; labels come from the subdirectory names (sorted)`. So you point it at `data/lenses-sample/lenses` and the alphabetically sorted folders become label 0 (`no_sub`) and label 1 (`sub`) — and the same loader handles Model I's `.npy` folders, including the quirk where some DeepLense files wrap the image in a NumPy object array (`data.py` unwraps it). JPEGs are converted to grayscale, and every image is standardized per-image — mean subtracted, divided by standard deviation — in `_to_tensor()`.

One last thing in [data.py](../../src/lensbench/data.py): `SyntheticLensing`, a cartoon generator that fakes the three classes (smooth arc, point blobs, stripe pattern) so the training loop can run with zero downloads. The warning at the top of the file says it best: it "carries no physics — never report results on it."

With the task defined, the next question is how a neural network actually learns to tell these three apart — that's [04-deep-learning-primer.md](04-deep-learning-primer.md).