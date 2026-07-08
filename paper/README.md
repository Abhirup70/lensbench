# Paper (ML4PS workshop draft)

Scaffold for the 4-page NeurIPS ML4PS short paper. **Not a finished draft** —
every `\TODO{}` and bracketed `[.]` is a placeholder to fill once the Model I
sweep produces real numbers (`runs/sweep-model1/results.txt`).

## Build

```bash
# needs a TeX distribution (e.g. MacTeX / TinyTeX) with the NeurIPS style file
cd paper
# download neurips_2024.sty (or the current ML4PS style) into this folder first
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Fill order (once results exist)

1. Table 1 from `results.json` (accuracy, AUC, ECE, post-temperature ECE).
2. Reliability diagrams + accuracy-vs-params Pareto figure.
3. Abstract headline sentence — **write last**, report what the data shows.
4. Discussion: honest limitations (sim-to-real gap, in-distribution calibration).
5. Verify every `refs.bib` entry (authors/year/venue) before submission.

See `../docs/PAPER_PLAN.md` for venues, deadlines, and the contribution statement.
