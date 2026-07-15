# What is dark matter?

**What you'll understand after reading this:** why astronomers are confident that roughly five-sixths of the matter in the universe is invisible and is *not* made of atoms; the handful of independent observations that force that conclusion; what the two candidate families this project cares about — cold dark matter and ultralight axion-like particles — actually are; and the single idea the whole codebase rests on: the two candidates look identical on large scales but leave *different fingerprints in the small-scale structure inside galaxies*, which is what LensBench's classifier is trained to tell apart.

## Dark matter is a bookkeeping discrepancy

Astronomy has two independent ways to weigh things. You can add up the light — count the stars and gas and convert brightness to mass. Or you can watch how things *move* — gravity doesn't care whether mass glows, so orbits reveal the total mass, luminous or not.

For nearly a century, virtually every time both methods have been applied to the same object, the motion-based answer has come out several times larger than the light-based one. "Dark matter" is the name for that gap. The story of how the gap became undeniable is told in five acts resting on three independent kinds of physics — that redundancy is why the field takes it so seriously. (For the full history, the best single read is Bertone & Hooper, *A History of Dark Matter*, [arXiv:1605.04909](https://arxiv.org/abs/1605.04909).)

### Act 1 — 1933: Zwicky weighs a cluster of galaxies

Fritz Zwicky measured how fast individual galaxies were whizzing around inside the Coma cluster, a swarm of thousands of galaxies. Their speeds tell you how strong the cluster's collective gravity must be: too little gravity and the galaxies would have flown apart long ago, like water drops off a spinning tennis ball. The gravity needed was *far* more than the visible stars could supply. Zwicky called the unseen stuff *dunkle Materie* — dark matter — and was largely ignored for forty years.

### Act 2 — 1970s: Rubin times the stars in spinning galaxies

Vera Rubin (with Kent Ford) measured *rotation curves*: how fast stars and gas orbit at different distances from a galaxy's center. In our solar system, planets farther from the Sun orbit slower — Neptune crawls compared to Mercury — because nearly all the mass sits in the middle. For a body on a circular orbit, gravity fixes the speed:

$$v(r) = \sqrt{\frac{G\,M(r)}{r}}$$

Read that as: the orbital speed $v$ at distance $r$ from the center is set by $M(r)$, the total mass enclosed *inside* radius $r$ ($G$ is just Newton's gravitational constant, a fixed number). Once you're outside most of the visible mass, $M(r)$ should stop growing and $v$ should fall off as you go farther out.

It doesn't. Rubin found rotation curves that stay *flat* — stars at the visible edge of a galaxy orbit about as fast as stars halfway in. The only way the equation allows that is if $M(r)$ keeps growing with $r$: every galaxy sits inside a huge, roughly spherical cloud of unseen mass, a **halo**, extending far beyond the starlight. (Where the solar-system analogy breaks: a galaxy's visible mass is spread through a disk, not parked at the center — but astronomers account for that, and the curves still shouldn't be flat.)

### Act 3 — Weighing with bent light

Einstein's general relativity says mass bends the path of light. A massive galaxy or cluster acts as a **gravitational lens**, distorting and multiplying the images of whatever sits behind it. Crucially, the amount of bending measures the total mass along the line of sight, with no assumptions about orbits and no need for the mass to emit anything. Lensing maps of galaxies and clusters confirm the same factor-of-several excess of mass over light — a third, fully independent method agreeing with the first two. This is the tool this entire project is built on, so it gets its own chapter: [02-gravitational-lensing.md](02-gravitational-lensing.md). (The standard review is Massey, Kitching & Richard, [arXiv:1001.1739](https://arxiv.org/abs/1001.1739).)

### Act 4 — The Bullet Cluster: dark matter caught separating from atoms

The Bullet Cluster is two galaxy clusters photographed just after smashing through each other. Picture two crowds running through one another: the runners (galaxies, and — as it turns out — the dark matter) pass through almost untouched, but the mud they were dragging (the hot gas, which is most of the *ordinary* matter and interacts electromagnetically) splatters and piles up in the middle.

X-ray telescopes show the gas stuck in the collision zone. Gravitational lensing shows most of the *mass* kept going, riding ahead with the galaxies. Mass and atoms are sitting in visibly different places. That's very hard to explain by tweaking the law of gravity — modified-gravity proposals like MOND try to make the visible matter itself generate the extra pull, but here the extra pull is centered where the visible matter *isn't*. (Honesty note: modified-gravity advocates have contested the interpretation, but it remains the cleanest single image arguing that dark matter is a substance.)

### Act 5 — The baby picture: the cosmic microwave background

The cosmic microwave background (CMB) is the light released 380,000 years after the Big Bang, still streaming at us from every direction. Before that moment, the universe was a hot plasma in which sound waves sloshed back and forth. Ordinary matter felt the pressure of light and bounced; dark matter felt only gravity and didn't. The frozen pattern of those sound waves — the sizes of the hot and cold spots in the CMB — acts like the overtones of a struck bell: the mix of ingredients sets the tone. (Where the bell analogy breaks: the bell rang exactly once, and we see a snapshot of the ringing, not a sound.)

Fitting that pattern yields a precise recipe for the universe: about **5% ordinary matter, 27% dark matter, 68% dark energy** (dark energy is a separate mystery — it pushes space apart and plays no role in this project). The CMB doesn't just demand dark matter; it demands dark matter *that ignores light*, which no kind of atom does.

## What dark matter is not

**Not ordinary atoms.** Physicists call ordinary matter — anything built from protons and neutrons — *baryonic*. Two completely independent measurements pin down the cosmic baryon budget. First, Big Bang nucleosynthesis: in the universe's first few minutes, hydrogen fused into helium and traces of deuterium, and the leftover amounts depend sensitively on how dense the baryons were; the measured abundances say baryons make up about 5% of the cosmic budget. Second, the CMB peak pattern above independently says: 5%. Both agree, and both fall a factor of five-plus short of the total matter. So the dark stuff can't be hidden atoms. Even dim baryonic objects — rogue planets, faint dead stars, black holes (collectively "MACHOs") — were hunted directly with *microlensing* surveys, which stare at millions of stars and wait for the brief brightening when a dark object's gravity drifts in front of one, and ruled out as the main component.

**Not neutrinos.** Neutrinos are real, dark, and abundant, so they were the obvious first suspect. But they're far too light, which made them *fast* — near light speed in the early universe. Physicists call fast dark matter "hot." Hot particles stream out of small gravitational clumps before those clumps can grow, so a neutrino universe would build enormous structures first and fragment them into galaxies later. The real universe did the opposite: galaxies are older than the clusters they live in. Small-scale structure survived, so the dark matter must have been slow — **cold** (or at most lukewarm).

## The candidate zoo (the two this project cares about)

Dozens of candidates survive those constraints. LensBench cares about two families at nearly opposite ends of the mass scale.

### Cold dark matter: heavy, slow, and clumpy all the way down

**Cold dark matter (CDM)** is the default assumption of modern cosmology: some heavy, slow-moving particle that interacts through gravity and, at most, feebly through anything else. The classic concrete candidate is the **WIMP** (weakly interacting massive particle), roughly between one and a few thousand proton masses. (Honesty note: decades of increasingly sensitive underground detectors have not found a WIMP; CDM as a *behavior* is well supported, but the identity of the particle is wide open.)

Because CDM particles are slow, gravity can pack them into clumps of every size. Structure forms *hierarchically*: tiny halos form first, then merge into bigger ones, which merge again. The crucial prediction is that this never cleans up after itself — a galaxy-sized halo should still contain thousands of surviving smaller clumps, called **subhalos**, orbiting inside it, down to masses far too small to hold any stars. Point-like, invisible lumps scattered through every halo: that is CDM's small-scale signature.

### Axions and fuzzy dark matter: a particle so light it becomes a wave

At the other extreme sit **axions** and their generalizations, *axion-like particles*. The original axion was proposed to fix an unrelated puzzle in nuclear physics, but the idea generalizes to ultralight versions, around $10^{-22}$ eV (an electron-volt is the particle physicist's unit of mass) — about $10^{28}$ times lighter than an electron.

Quantum mechanics assigns every particle a wavelength that grows as the particle gets lighter and slower: $\lambda = h/(mv)$, where $h$ is Planck's constant, $m$ the mass, and $v$ the speed. For a particle this light moving at galactic speeds, that wavelength is *thousands of light-years*. Individual particles stop being a useful picture; the galaxy's dark matter behaves as one coherent quantum wave — hence the nickname **fuzzy dark matter**.

Waves do things particle swarms don't: they interfere. Instead of point-like subhalos, a fuzzy-dark-matter halo is filled with a shimmering pattern of overlapping ripples — dense granules where crests reinforce, and lines of *zero* density where they cancel, around which the field circulates like a whirlpool: **vortices**. A decent mental image is the speckle pattern of a laser on a wall. (Where that analogy breaks: laser speckle is light and carries almost no mass; here the interference pattern *is* the mass, and its lumps and voids pull on passing light gravitationally.) Honesty note: this regime is genuinely unsettled physics — the axion mass is unknown across many orders of magnitude, and the vortex phenomenology comes largely from simulations.

## The key idea: small scales are the fingerprint

Here is the sentence the entire project rests on. On large scales — the CMB, the cosmic web of galaxies — cold dark matter and ultralight axions predict the *same* universe; both are "cold enough" to match every large-scale survey. Where they disagree is *inside* galaxy halos, on scales of thousands of light-years and below: CDM predicts swarms of point-like subhalos, fuzzy dark matter predicts smooth cores plus wave interference and vortices, and a halo with no substructure at all would point somewhere else again. **Substructure is the fingerprint that tells the candidates apart** — big-picture observations can't do it, small-scale ones can.

Strong gravitational lensing is one of the few tools that can *image* that substructure, because the lumps perturb the lensed arcs whether or not they contain a single star ([02-gravitational-lensing.md](02-gravitational-lensing.md)). The DeepLense simulations this project builds on turn the question into a three-way image classification, which is exactly the label set hard-coded in [data.py](../../src/lensbench/data.py):

```python
DEFAULT_CLASSES = ("no_sub", "cdm", "axion")
```

No substructure, CDM subhalos, axion vortices — one class per hypothesis from this chapter. Even the physics-free synthetic stand-in generator in the same file mimics the visual logic: its `cdm` class adds "a few point-like blobs (subhalo-like)" to a smooth arc and its `axion` class adds a "coherent stripe pattern (interference-like)" — with the blunt warning at the top of the file that it "carries no physics — never report results on it." What the *real* simulated classes contain, and what the images actually look like, is the subject of [03-the-three-classes.md](03-the-three-classes.md).

## Further reading

- Bertone & Hooper, *A History of Dark Matter* — [arXiv:1605.04909](https://arxiv.org/abs/1605.04909). The evidence story above, told properly.
- Massey, Kitching & Richard, *The dark matter of gravitational lensing* — [arXiv:1001.1739](https://arxiv.org/abs/1001.1739). How lensing became the tool of choice; the bridge to the next chapter.
- Unfamiliar terms are collected in [07-glossary.md](07-glossary.md).