# Does clamping make steering more reliable?

A matched-mean test of per-prompt spread in activation steering: replace an added steering vector with a clamp that sets each prompt's projection on the concept direction to a fixed value, and ask whether the effect becomes more consistent across prompts at the same average effect.
Everything ran on CPU, no GPU and no paid API. The paper is `paper/main.tex` (13 pages, compiles with `pdflatex`); every number in it is generated from `results/` by `analysis/build_paper.py`.

## Result

The hypothesis that a clamp narrows the per-prompt spread of steering at matched mean effect was not supported, and the evidence for a null is weaker than it first looked. The day-one test on Qwen2.5-0.5B layer 12 failed: the starting projection of a prompt explained none of the variance of its additive effect (R^2 under 0.001), and the clamp's spread on the logit metric was 1.92, 1.18 and 1.01 of the add's at three matched effects (rule: stop if the correlation of starting projection and effect is under 0.2 in absolute value at the middle target, or the clamp's spread is above 0.8 of the add's at two of three). The decision and the pivot to a dispersion-null paper were written down before the generation runs of the main comparison (`results/killtest_decision.md`; a written decision in the repo, not an external registration).

The full comparison ran on 8 cells (Qwen2.5-0.5B sentiment, formality, sports; Qwen2.5-1.5B sentiment; GPT-2 medium sentiment, formality, sports; a GPT-2 small SAE feature), three matched targets each. Of 24 comparisons, 23 matched the mean within 0.03 after up to three corrections (four of the 23 use the second or third correction, which was added after the first results; the Qwen sports top target could not be matched, and its last two corrections reran the same clamp level). The clamp-to-add ratio of spreads ran from 0.81 to 1.11 (median 0.98), and the smallest Holm-adjusted p over the 23 matched rows is 0.86. Pooled by random effects the ratio is 1.001 (0.977 to 1.026), which is descriptive only and kept out of the abstract, because this interval is too narrow to use as a bound: the SAE cell carries 61 percent of the weight and three cells carry 86 percent, the interval without the SAE cell is 0.950 to 1.026, and the four sentiment cells share their prompts.

The main caveat is the outcome score. In 17 of the 23 matched rows at least 88 percent of the judge scores of both arms lie below 0.1 or above 0.9, so the score is nearly binary, its standard deviation is set by its mean, and matching the mean pins the ratio of spreads near one for any pair of edits (the ratio implied by the two means correlates 0.70 with the observed ratio on the log scale). Scoring each prompt by its change from the unsteered score instead of its final score moves the median ratio from 0.98 to 1.02 and puts 14 of the 23 rows on the other side of one (no row survives Holm either way). On the logit difference, which is not saturated, the clamp's spread is larger than the add's at 16 of 20 evaluable targets in the stored calibration sweeps (medians 1.62, 1.18, 1.02 at the 25, 50 and 75 percent targets; exploratory, next-token effect, no intervals). The cells with a continuous score are the two formality cells, with ratios 0.89, 0.95, 0.92 (Qwen) and 1.00, 1.11, 1.06 (GPT-2 medium), from 100 prompts each. The row that looked narrowest among the sentiment cells (Qwen sentiment, top target, 0.81) moves to 0.99 under a second sentiment judge. The unsaturated experiment that would settle the question (a continuous outcome on the same prompts, a same-arm replicate for the noise floor, a larger model) has not been run, so this is a technical report and not a result about steering in general.

Why the hypothesis failed on the logit metric: the spread of the additive effect is about 0.6 of its mean at the three target effects on Qwen sentiment (it falls to 0.46 at the strongest strengths), and the starting projection, the mean projection and the baseline logit difference explain under 0.001, under 0.001 and 0.07 of its variance. A rank-4 subspace clamp widened the spread, and layers 6, 9, 12, 15 and 18 repeat the day-one pattern. Under sampling the within-prompt variance of compliance is several times the between-prompt variance in both forms.

Stored files `results/table_main.json` and `results/meta.json` predate the corrected analysis: the stored Holm adjustment runs over 26 rows (minimum 0.967) and the paper recomputes it over the stated 23-row family (minimum 0.86) in `analysis/build_paper.py`; the Qwen 1.5B top-target interval is a bootstrap artifact of near-ceiling scores and the logit-scale pool contains NaN.

## Layout

```
steer/        hooks (add, clamp, SAE add, SAE clamp, subspace clamp), directions, SAE loader, generation, calibration pipeline
scoring/      judges, logit metric, KL meter, continuation NLL, statistics (permutation test, bootstrap, Holm, ANOVA split)
experiments/  00_bench, 01_killtest, 02_run_model (cells), 03_extra (gain regression, subspace clamp, layer scan), 03c_layer18, 05_sampling, 06_rematch
analysis/     cell tables, pooled estimate and cross-judge table (meta.py), paper builder
tests/test_hooks.py   clamp projection to 3e-6, add of zero is a no-op, padding and first token untouched, batch/pad agreement (PASS)
results/      raw per-cell JSON (continuations, judge scores, levels), kill-test, extra, sampling, meta
paper/        main.tex, figure.md, template, generated numbers.json
```

## Changes from the build spec, and what was not done

- The hypothesis became two-sided after the failed day-one test; the one-sided direction is in the data files (`perm_one`).
- The planned Pitman-Morgan test was replaced by a paired permutation test, because its normality assumption fails for bounded scores near the ceiling (it gave p = 1e-4 for a ratio whose bootstrap interval spans 1). This was decided after seeing the Qwen sentiment result; the old p-values remain in `results/table_main.json` (`p_pm`).
- The planned equivalence test (TOST, margin 0.03) was underpowered at n = 200, so a matched row means |mean difference| <= 0.03 after the planned correction trigger. Second and third corrections (`06_rematch.py`) were added afterwards for rows still unmatched; this was decided after seeing the first results and is recorded in the cell files (`rematch`).
- Scale: formality and sports cells use 100 prompts and 24 new tokens; neutral set for KL is 24 passages at 8 positions; the logit sweep uses 8 strengths and 100 prompts in calibration; the logit metric projects only the 16 concept and opposite tokens; NLL uses the first 60 prompts; the layer scan uses 100 prompts and 8 strengths; the sampling check uses the middle target only; the 1.5B cell covers sentiment only with the middle target for controls.
- A fallback bug in the calibration of the clamp level (it chose the extreme level when the target lay below the clamp's range) affected the Qwen sports cell and was fixed for later cells.
- The cross-judge scores are analysed for the sentiment cells only. The pooled estimate takes each cell once and weights by bootstrap standard errors, which are wide for the 1.5B top target (bimodal scores near the ceiling).
- The Bagheri paper (arXiv 2612.19679) listed in the build spec as the source of a read/write mismatch failure route is about neuron clamps under optimized prompt embeddings and is not cited for that.

## Status

Technical report, not peer reviewed. The numbers in the paper are exploratory outputs of the scripts in this repository, not final numbers from a locked evaluation run. The paper's null is weak for most cells because the judge scores are nearly binary (see the paper), so read it as a design lesson about matched-mean spread tests and not as evidence about steering in general. Archived on Zenodo: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25401733.svg)](https://doi.org/10.5281/zenodo.25401733) (concept DOI, resolves to the latest version).

Local paths in logs and result files are shown as `<HOME>`. Model weights are not included; `steer/common.py` pins the revisions to download.
