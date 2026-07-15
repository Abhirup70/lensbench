# Gravitational lensing: using galaxies as telescopes

**What you'll understand after reading this:** why light bends when it passes a massive object, what a strong gravitational lens looks like (arcs and Einstein rings), why lensing is the only tool that photographs *all* mass — dark matter included — and why the tiny distortions that dark matter substructure leaves on lensed arcs are (a) the whole scientific point of this project and (b) too subtle for humans to classify by eye, which is exactly where the machine learning in this repo comes in.

## Light bends around mass

Einstein's general relativity says that mass curves space and time around it, and light follows that curvature. A light ray passing near a heavy object doesn't travel in a straight line — it gets deflected toward the object, the same way a car rolling dead ahead over hilly terrain ends up following a curved path: the ground bends the route, not the steering.

This was confirmed in 1919, during a total solar eclipse. Arthur Eddington's expeditions photographed stars whose light passed close to the darkened Sun and found their apparent positions shifted — in agreement with Einstein's predicted deflection of 1.75 arcseconds for light grazing the Sun's edge (an arcsecond is 1/3600 of a degree), and twice what Newton's gravity alone would give. That measurement made Einstein a household name, and it made "gravity bends light" an observed fact rather than a theory.

The deflection is tiny for a star like the Sun. But an entire galaxy — hundreds of billions of stars plus, as [01-what-is-dark-matter.md](01-what-is-dark-matter.md) explains, five times more dark matter — bends light strongly enough to visibly rearrange the images of things behind it.

## Strong lensing: arcs and Einstein rings

Now line three things up: a distant background galaxy (the *source*), a massive foreground galaxy (the *lens*), and us. Light from the source that would otherwise miss Earth gets bent by the lens galaxy's gravity and redirected toward us. We see the source's light smeared into stretched **arcs** curving around the lens — and if the alignment is nearly perfect, the arcs join into a complete circle of light called an **Einstein ring**.

A decent home demo: hold the base of a wine glass over a candle flame and look through the thick glass near the stem — the flame smears into arcs and, dead center, a ring. The analogy breaks down in one important way: glass bends light by *refraction* (light slows down inside glass, and blue light bends more than red). Gravity curves *spacetime itself*, so every wavelength follows the same bent path — radio, visible, X-ray, all deflected identically. That achromatic bending is one signature astronomers use to confirm something really is a lens.

The size of the ring is set by the **Einstein radius**, written $\theta_E$. It's the one equation genuinely worth having in this primer:

$$\theta_E = \sqrt{\frac{4GM}{c^2} \cdot \frac{D_{LS}}{D_L\, D_S}}$$

Reading it in plain English: $M$ is the lens galaxy's mass enclosed within the ring; $G$ and $c$ are the gravitational constant and the speed of light (fixed numbers of nature); and the three $D$'s are distances — observer-to-lens ($D_L$), observer-to-source ($D_S$), and lens-to-source ($D_{LS}$). The takeaway is the square root: **a heavier lens makes a bigger ring**. Measure the ring's angular size and you have weighed everything inside the ring — dark matter included, not just the glowing part. For a typical galaxy lens $\theta_E$ is about one arcsecond, roughly the apparent size of a small coin viewed from four kilometers away. Every image in the DeepLense datasets this project trains on is a small cutout centered on such a system.

There's a bonus in the chapter title: lensing also *magnifies*. The background galaxy's light is stretched and brightened, so a strong lens works as a natural telescope, letting us study galaxies that would otherwise be too faint. For this project, though, the lens itself is the specimen.

## Why lensing is THE tool for dark matter

Almost everything we know in astronomy comes from light: we see stars, gas, dust, or we watch how luminous things move. Dark matter emits nothing, absorbs nothing, reflects nothing — so every light-based method sees it only indirectly, through its tug on visible stuff.

Lensing is different in kind. The deflection of light depends on *mass*, full stop — it does not care whether that mass shines. When you photograph a lensed arc, its shape is a direct imprint of the total gravitational field it passed through. **You are literally photographing gravity.** Since most of a lens galaxy's mass is dark matter, the arc's shape is mostly a picture of the dark matter's distribution. This is why lensing is the standard tool for mapping dark matter; Massey, Kitching & Richard's review ([arXiv:1001.1739](https://arxiv.org/abs/1001.1739)) is the go-to survey of that program.

## The crucial subtlety: substructure writes its signature on the arcs

If the lens galaxy's dark matter halo were perfectly smooth — one big, featureless blob of mass — the arcs would be smooth too: clean, gently curving streaks of light. But as [01-what-is-dark-matter.md](01-what-is-dark-matter.md) sets up and [03-the-three-classes.md](03-the-three-classes.md) details, different dark matter theories predict different *texture* inside the halo:

- **Cold dark matter (CDM)** predicts the halo is peppered with thousands of small clumps called **sub-halos** — miniature dark matter halos orbiting inside the big one, most containing no stars at all. Each sub-halo near an arc adds its own tiny gravitational kick, denting and kinking the arc in a localized, blob-like way.
- **Axion-like ("fuzzy") dark matter** consists of particles so light they behave as a quantum wave on galactic scales. Instead of clumps, the halo carries **interference patterns** — ripples and vortices, like the standing-wave patterns on a vibrating drumhead. These imprint coherent, wavy distortions across the arc rather than isolated dents.

So the logic of the whole benchmark is: *smooth halo → smooth arcs; lumpy dark matter → lumpy distortions; wavy dark matter → wavy distortions.* Classify the distortion, and you've classified the dark matter. This three-way task — `no_sub` vs `cdm` vs `axion` — was posed by Alexander et al. ([arXiv:1909.07346](https://arxiv.org/abs/1909.07346)) on simulated lens images, and it's the task LensBench builds on.

A window-glass analogy: look at a distant streetlight through an old pane. A flawless pane shows a clean point of light; a pane with embedded bubbles adds localized dimples; a pane with ripples in the glass adds wavy shimmer. The breakdown, again: the window distorts by refraction and sits right in front of you, whereas the "flaws" here are invisible mass concentrations billions of light-years away — and unlike window bubbles, we can't walk up and inspect them; the distortion is our *only* access to them.

You can see this taxonomy directly in the repo. The synthetic stand-in generator in [data.py](../../src/lensbench/data.py) mimics exactly these three visual signatures so the training pipeline can be tested without the multi-gigabyte real dataset:

```python
class SyntheticLensing(Dataset):
    """Pipeline-test stand-in for DeepLense images.

    class 0 (no_sub): smooth Einstein-ring arc
    class 1 (cdm):    arc + a few point-like blobs (subhalo-like)
    class 2 (axion):  arc + coherent stripe pattern (interference-like)
    """
```

Note the honesty clause in that file's docstring: the generator "carries no physics — never report results on it." It's a caricature for plumbing tests; real conclusions require the physics-based DeepLense simulations. [06-code-walkthrough.md](06-code-walkthrough.md) covers how both are loaded.

One caveat worth stating plainly: the CDM-sub-halo prediction rests on well-tested simulations, but the axion side is less settled. The detailed appearance of interference features depends on the assumed particle mass and on simulation choices, so "axion class" really means "axion-like features *as modeled in these particular simulations*." [03-the-three-classes.md](03-the-three-classes.md) digs into this, and it's part of why the sim-to-real gap is a live concern for the whole field.

## Why this is hard by eye

Here's the catch: a sub-halo big enough to visibly kink an arc is rare. The typical perturbations from substructure change the arc's brightness at the level of a few percent or less — comparable to, or below, the pixel noise in a single telescope image. Detecting an individual sub-halo the traditional way means months of careful physical modeling of one exceptional system; the 2026 detection of a sub-halo in the lens PJ011646 ([arXiv:2605.21212](https://arxiv.org/abs/2605.21212)) shows the payoff, and also how painstaking each such analysis is.

But a signal buried in noise in any *single* image can still be learnable in the statistical sense: across thousands of images, lumpy perturbations and wavy perturbations have different characteristic patterns, even when no human could point at any one pixel and say "that's a sub-halo." Extracting faint, distributed patterns from many noisy images is precisely what convolutional neural networks are good at — that's the subject of [04-deep-learning-primer.md](04-deep-learning-primer.md).

## The flood is coming: Rubin/LSST

Why does this need to work *now*? Today astronomers have on the order of hundreds of confirmed strong lenses, accumulated over decades. The Vera C. Rubin Observatory's Legacy Survey of Space and Time (LSST) — a ten-year movie of the entire southern sky — is expected to push that to **roughly 100,000 or more**. The case for lens-analysis tooling at that scale is laid out in the LSST dark matter sensitivity study at [arXiv:2604.07438](https://arxiv.org/abs/2604.07438) (item 9 in [READING_LIST.md](../READING_LIST.md)).

No team of humans can model 100,000 lenses one by one. The realistic pipeline is: fast ML classifiers scan everything and flag the systems most likely to carry substructure signals; expensive per-system modeling is spent only on the best candidates. And that triage role is exactly why this project obsesses over more than raw accuracy: if the classifier says "90% probability of CDM substructure," telescope time gets allocated on that number, so the probability had better *mean* 90%. Whether it does is the calibration question at the heart of LensBench's [PAPER_PLAN.md](../PAPER_PLAN.md), and the subject of [05-trusting-the-model.md](05-trusting-the-model.md).

## Where this leaves us

You now have the physical chain: mass bends light → a galaxy in front of a galaxy makes arcs and rings → the arcs photograph the lens's total mass, mostly dark → texture in the dark matter leaves faint, characteristic fingerprints on the arcs → the fingerprints are too subtle and too numerous for eyes, so we train networks to read them. Next, [03-the-three-classes.md](03-the-three-classes.md) looks closely at the three fingerprint types the DeepLense simulations encode — and what each would mean for the nature of dark matter if found in real sky data.