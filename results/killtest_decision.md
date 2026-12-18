# Day-one kill test: outcome and decision (2026-12-16, recorded before any generation run)

Setup as in spec 6.1: Qwen2.5-0.5B-Instruct, layer 12, sentiment direction from 100+100 SST-2 sentences, 200 held-out prompts, logit metric LD, 12 strengths per form,
three matched target means at 25, 50, 75 percent of the largest add effect with neutral-text KL below 1 nat (2.615 logits), so 0.654, 1.308 and 1.961.

| target | std(add) | std(clamp) | ratio | r(p_i, e_i) under add |
|---|---|---|---|---|
| 0.654 | 0.395 | 0.759 | 1.92 | 0.136 |
| 1.308 | 0.810 | 0.960 | 1.18 | -0.001 |
| 1.961 | 1.243 | 1.255 | 1.01 | -0.083 |

Kill rule: |r| < 0.2 at the middle target, or ratio > 0.8 at two of three targets. Both conditions trigger. The hypothesis "clamp gives tighter per-prompt compliance at matched mean" is not supported on this cell.

Observation that drives the pivot: under add, std(e) is a constant 0.6 of mean(e) across all 12 strengths (0.61, 0.61, 0.60, 0.61, 0.62, 0.63, 0.63, 0.62, 0.57, 0.52, 0.49, 0.46), i.e. each prompt has its own multiplicative gain.

Decision (spec 6.1, fallback 2): keep the full pipeline and report the result as a dispersion null with a mechanism. Hypotheses are now two-sided; the one-sided pre-registered
direction (std(clamp) < std(add)) is reported next to the two-sided test. Extra arms added because of the kill: (a) gain predictor, regress per-prompt effect on the baseline logit
difference and on the starting projection; (b) rank-4 subspace clamp on the logit metric; (c) layer scan {6, 9, 15, 18} and mean-over-tokens projection as the pre-registered alternatives (reported in full, not selected on).
The layer scan was reduced from the spec (8 strengths, 100 prompts) because the machine's CPU is shared; this is recorded as a change.
