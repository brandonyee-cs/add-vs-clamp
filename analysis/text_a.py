ABSTRACT = r"""
Activation steering is offered as a way to enforce a policy on a language model at inference time, which makes the spread of its effect across prompts as important as its average.
We ask whether replacing an added steering vector with a clamp, which sets each prompt's projection on the concept direction to a fixed value, narrows that spread at the same average effect.
A first test on Qwen2.5-0.5B failed the hypothesis that the clamp narrows the spread, and we ran the full comparison anyway on @@n_cells@@ cells, with up to three matched average effects each.
The clamp-to-add ratio of the spread of final compliance ranged from @@ratio_lo@@ to @@ratio_hi@@ in the matched rows, and no difference survived correction for multiple comparisons.
That null says little about steering by itself, because in @@n_sat@@ of the @@n_prim@@ matched rows at least @@sat_thr@@ percent of the judge scores lie below 0.1 or above 0.9. For scores that close to binary the mean largely fixes the spread, so matching the mean leaves little room for a difference in spread.
Scoring each prompt by its change from the unsteered score instead of its final score moves the median ratio to @@chg_med@@ and switches @@chg_switch@@ of the @@n_prim@@ rows to the other side of one, again with no row surviving correction.
On the logit difference of the first test, the one outcome that is not saturated, the clamp's spread was larger than the add's at all three matched effects (1.92, 1.18 and 1.01), and the stored calibration sweeps of all eight cells, an exploratory next-token measure without intervals, give a larger spread for the clamp at @@logit_n_gt1@@ of @@logit_n_eval@@ evaluable targets, @@logit_near1@@ of them within 0.03 of one.
We therefore find no evidence that a clamp narrows the spread of steering across prompts. Whether it widens the spread at weak effects is suggested by next-token effects in a few sentiment cells and is not supported by the generated-text scores at the weakest target, and the data cannot establish equal spread.
"""

S1 = r"""
Activation steering changes a language model's output by editing a hidden state during the forward pass.
A company that sells steering as a way to enforce a policy at inference time needs more than a good average effect, because a policy that holds for nine prompts in ten is not enforced.
Earlier work shows that the effect of an added steering vector varies widely from input to input and sometimes reverses \cite{tan2024,braun2025}.
A second form of edit, which we call a clamp, replaces the hidden state's projection on the concept direction with a fixed value, so that every prompt ends at the same place along that direction; similar edits control refusal \cite{ace}.
The two forms are both used when training steering vectors, and one such study analyses the clamp in the infinite-width limit and reports scores for both forms in its appendix \cite{bao2026}.
The papers above do not report how much the effect varies from prompt to prompt at the same average effect, and that is the comparison we make.
The short answer is that no cell shows a narrower clamp after correction, and that most cells cannot, because their outcome score is nearly binary.

The reason to expect a difference is simple.
An added vector moves every prompt by the same amount, so a prompt that starts far from the target stays far from it, while a clamp sends every prompt to the same point.
If the starting position explains a share $R^2$ of the variance of the additive effect, and behavior depends on the position after the edit, then a regression view suggests that the clamp should leave a fraction $\sqrt{1-R^2}$ of the additive spread; this is a heuristic and not a derivation, and Section~\ref{sec:why} shows when it fails.
We state this heuristic here and test it in Sections~\ref{sec:kill} to~\ref{sec:why}.
"""

S2 = r"""
We use three concepts, each with a direction and a judge.
For sentiment the direction comes from 100 positive and 100 negative sentences of SST-2 (\texttt{stanfordnlp/sst2}) and the judge is DistilBERT fine-tuned on SST-2; for formality it comes from the 100 most and 100 least formal sentences of the Pavlick and Tetreault ratings (\texttt{osyvokon/pavlick-formality-scores}), judged by \texttt{s-nlp/roberta-base-formality-ranker}; for topic it comes from 100 sports and 100 other news items of AG News, judged by \texttt{cardiffnlp/tweet-topic-21-multi}.
The models are Qwen2.5-0.5B-Instruct and GPT-2 medium at layer 12, Qwen2.5-1.5B-Instruct at layer 14 for sentiment only, and GPT-2 small at the input of block 6, where a sparse autoencoder with 24,576 features is available (\texttt{jbloom/GPT2-Small-SAEs-Reformatted}); all weights and data are pinned by revision in \texttt{steer/common.py}.
The direction $u$ is the unit difference of the mean hidden states of the two sets, $\mu$ is the mean hidden state on 24 neutral Wikipedia passages, and $\sigma$ is the standard deviation of the projection $p=u\cdot(h-\mu)$ over their tokens, so that strengths are in units of $\sigma$ and comparable across models.

The two edits act on every token except the first, during the prompt and at each decoding step.
An \emph{add} of strength $a$ sets $h'=h+a\sigma u$, and a \emph{clamp} to level $k$ sets $h'=h+(k\sigma-p)u$, so that the projection of every edited token is exactly $k\sigma$.
For the sparse autoencoder the add moves the decoder direction of one feature by $a$ times that feature's standard deviation, and the clamp sets the feature's activation to $k$ times it while keeping the reconstruction error.
The feature is the one with the largest standardized difference between the two contrast sets among those active on at least 5 percent of their tokens.
Unit tests check that a clamp produces the stated projection (a measured error of about $3\times10^{-6}$ against an asserted tolerance of $10^{-4}$), that an add of zero changes nothing, that padding and the first token are untouched, and that a single prompt and a padded batch agree.

Each cell uses 200 prompts for the sentiment cells, including the sparse-autoencoder cell, and 100 for the formality and sports cells, taken from held-out data and cut to their first 6 to 10 words, with 32 greedy new tokens (24 in the 100-prompt cells).
Three target average effects are fixed before generation as 25, 50 and 75 percent of the largest mean effect of the add on a logit difference between concept and opposite words, among strengths whose KL divergence from the unsteered model on neutral text stays below one nat.
For each target we find the add strength and the clamp level that reach it, generate, score each continuation with the judge, and, if the mean compliance of the two forms differs by more than 0.03, correct the clamp level by interpolation over all clamp runs so far and generate again, up to three corrections in all.
A comparison is called matched when the final difference is at most 0.03, and only matched comparisons enter the test; the first correction is part of the main run, and the second and third were added after we had seen the first results for the rows that were still unmatched, which the code records and which Table~\ref{tab:main} marks with a dagger (@@n_late@@ of the @@n_prim@@ matched rows).
Compliance is the judge's probability for the target pole, and the outcome is the standard deviation of compliance over prompts for the same prompts under the two forms.
We test equal spread with a paired permutation test that swaps the two scores within each prompt after centering each arm, report a bootstrap interval for the ratio of standard deviations, and correct the family of matched comparisons for multiplicity by Holm's method.
The permutation test replaces the Pitman--Morgan test that we had planned; its normality assumption fails for bounded scores that pile up near one, and it gave a p-value of $10^{-4}$ for a ratio whose bootstrap interval spans one, so we do not use it.
Three choices were made after we had seen results: this test, the second and third corrections, and the two-sided hypothesis.
"""

S3 = r"""
The first run was a test of the prediction, on the logit difference and without generation, before any claim could rest on the later runs.
On Qwen at layer 12 with 200 prompts, we measured for each prompt the effect $e_i$ of an add on the logit difference and the starting projection $p_i$ at the last prompt token, and compared the spread of $e_i$ under add and under clamp at the three targets.
The plan was to stop if the correlation between $p_i$ and $e_i$ at the middle target fell below 0.2 in absolute value, or if the clamp's spread was above 0.8 of the add's at two of three targets.
Both conditions held, as Table~\ref{tab:kill} shows.

\begin{table}[H]\centering\small
\begin{tabularx}{\linewidth}{@{}lrrrr@{}}
\toprule
Target effect & Spread, add & Spread, clamp & Ratio & Correlation of $p_i$ and $e_i$\\
\midrule
@@table_kill@@
\bottomrule
\end{tabularx}
\caption{First test, logit-difference effect on 200 Qwen sentiment prompts at layer 12. The correlation is under the add.}\label{tab:kill}
\end{table}

Figure~\ref{fig:front} shows why the clamp does not help in this metric.
The standard deviation of the additive effect is about 0.6 of its mean at the three target strengths and for most of the 12 strengths in Figure~\ref{fig:front}, so on this metric each prompt behaves as if it had its own gain, and where a prompt starts on the concept direction does not predict that gain; on the judge score the spread instead falls as the target rises.
At weak levels the clamp does harm, since it lowers the projection of prompts that already lie above the target.

\fig{\begin{tikzpicture}
\begin{axis}[width=7.4cm,height=5.6cm,xlabel={mean effect on logit difference},ylabel={spread across prompts},axis lines=left,tick align=outside,
 tick label style={font=\footnotesize},label style={font=\small},legend style={at={(1.04,0.5)},anchor=west,draw=none,font=\footnotesize},legend cell align=left]
\addplot[base,mark=*,mark size=1.2pt] coordinates {@@front_add@@};
\addplot[model,dashed,mark=square*,mark size=1.2pt] coordinates {@@front_clamp@@};
\legend{add,clamp}
\end{axis}
\end{tikzpicture}}{Spread of the per-prompt effect against its mean, one point per strength, for 12 strengths of each form (Qwen, layer 12, sentiment). The two curves nearly coincide above a mean effect of 1.5, and the clamp is wider below it.\label{fig:front}}

We recorded the decision before running anything else (\texttt{results/killtest\_decision.md}).
The argument of the introduction predicts a ratio near one when the explained variance is near zero, so what the first test refuted is the hypothesis that the clamp narrows the spread, in one cell and one metric.
The runs continue, because a dispersion result across models and concepts is still informative, and the hypothesis is tested on generated text from here on.
The test is two-sided from here on; the one-sided p-values for the planned direction are stored with the table in \texttt{results/table\_main.json}.
"""

S4 = r"""
Table~\ref{tab:main} gives the comparison on generated text for every cell and target.
Each row is one pair of runs on the same prompts, with the mean compliance of the two forms, their spreads, the ratio of the clamp's spread to the add's with a bootstrap 95 percent interval, and the two-sided permutation p-value, adjusted by Holm's method where the comparison is matched.
The family has @@n_prim@@ matched comparisons, and the rows that could not be matched, @@n_unmatched@@ in all and all from @@unmatched_cells@@, are shown with their unadjusted p-value in brackets and excluded because the clamp could not be brought within 0.03 of the add's mean after up to three corrections; the last two corrections of the Qwen sports top target reran the same clamp level, so we have not shown that no level reaches the add's mean.


Among the matched rows the ratios of the clamp's spread to the add's run from @@ratio_lo@@ to @@ratio_hi@@ with a median of @@ratio_med@@, and @@n_lt1@@ of @@n_rows@@ are below one; an unmatched row is not compared because a clamp that moves the mean far less than the add has a smaller spread for that reason alone.
The smallest unadjusted two-sided p-value is @@p_min@@ and the smallest Holm-adjusted value is about @@p_holm_min@@ (the permutation p-values carry Monte Carlo error of a few hundredths), so no row separates from one after correction.
Figure~\ref{fig:forest} places each ratio beside the value that the variance argument predicted, which is near one in most rows because the starting projection explains little of the additive effect, and is @@pred_sp_lo@@ to @@pred_sp_hi@@ in the sports rows, where the starting projection explains more of the variance of compliance; the sports rows are saturated, so they do not test the prediction either way.
The median ratio is @@med_qwen@@ in the Qwen cells and @@med_gpt@@ in the GPT-2 cells, and the intervals overlap one in nearly all rows, so we read the pattern as no detectable effect at these sample sizes, which does not exclude a small real one.

\fig{\begin{tikzpicture}
\begin{axis}[width=10.5cm,height=@@forest_h@@cm,xlabel={clamp spread divided by add spread},axis lines=left,tick align=outside,tick label style={font=\scriptsize},y tick label style={font=\fontsize{5}{5}\selectfont},label style={font=\small},
 ytick={@@forest_ytick@@},yticklabels={@@forest_ylabels@@},xmin=0.2,xmax=1.8,ymin=0.4,ymax=@@forest_ymax@@,y dir=normal]
\addplot[ghost] coordinates {(1,0.4)(1,@@forest_ymax@@)};
\addplot+[only marks,mark=*,mark size=1.6pt,color=okB,mark options={fill=okB},error bars/.cd,x dir=both,x explicit] coordinates {@@forest_obs@@};
\addplot+[only marks,mark=diamond*,mark size=2.2pt,color=okO,mark options={fill=okO}] coordinates {@@forest_pred@@};
\end{axis}
\end{tikzpicture}}{Ratio of the clamp's spread to the add's with bootstrap 95 percent intervals (blue), one row per matched cell and target, and the ratio predicted from the explained variance of compliance, $\sqrt{1-R^2}$ (orange diamonds), which uses the compliance score of each row and not the logit effect of the introduction. Rows are in the order of Table~\ref{tab:main}; the grey line is equal spread.\label{fig:forest}}

To summarize the matched rows we pooled the logarithm of the ratio over cells with a random-effects model, taking each cell once because its three targets share prompts and averaging their log ratios and standard errors within the cell, and weighting by the bootstrap standard errors.
The pooled ratio is @@pool_ratio@@ (95 percent interval @@pool_lo@@ to @@pool_hi@@) over @@pool_k@@ cells, @@pool_q@@ (@@pool_qlo@@ to @@pool_qhi@@) over the @@pool_kq@@ Qwen cells and @@pool_g@@ (@@pool_glo@@ to @@pool_ghi@@) over the @@pool_kg@@ GPT-2 cells, with no heterogeneity between cells beyond sampling error.
These intervals are narrower than the data warrant for two reasons.
The weights follow the bootstrap standard errors, so the sparse-autoencoder cell carries @@w_sae@@ percent of the weight and three cells carry @@w_top3@@ percent, and without the sparse-autoencoder cell the interval is @@pool_nosae_lo@@ to @@pool_nosae_hi@@.
The pooling also treats cells as independent although the four sentiment cells share their prompts and so do the two formality cells and the two sports cells.
We therefore do not claim that the data rule out a modest reduction.

The pooled estimate and the rows above all use the final score as the outcome, whereas the first test used the change that an edit makes to each prompt.
The last-but-one column of Table~\ref{tab:main} gives the ratio of the spread of the change from the unsteered score, $\mathrm{SD}(C-B)/\mathrm{SD}(A-B)$ for the clamp $C$, the add $A$ and the unsteered score $B$.
It has a median of @@chg_med@@, only @@chg_lt1@@ of @@n_prim@@ rows below one against @@n_lt1@@ for the final score, and @@chg_switch@@ rows on the other side of one; the smallest Holm-adjusted p-value is @@chg_holm_min@@.
Which outcome answers the question of consistency depends on whether a deployer cares about where a prompt ends or how far the edit moves it, and neither outcome shows a narrower clamp.
The larger problem is the score itself.
The Qwen 1.5B top target has an interval that spans almost the whole range of ratios, because nearly all of its scores lie above 0.9 and bootstrap draws with almost no spread inflate the ratio.
In @@n_sat@@ of the @@n_prim@@ matched rows at least @@sat_thr@@ percent of the judge scores of both arms lie below 0.1 or above 0.9, so the score is close to a yes or no per prompt (the other @@n_unsat@@ rows, all formality rows, have at most @@unsat_max@@ percent, so any threshold between those two values gives the same count), and the standard deviation of such a score is set by its mean.
The ratio that the two means imply alone, $\sqrt{m_c(1-m_c)}/\sqrt{m_a(1-m_a)}$, has a correlation of @@imp_corr@@ with the observed ratio on the log scale, and the observed ratio is within 3 percent of it in @@imp_close@@ of the @@n_prim@@ rows.
A matching tolerance of 0.03 in the mean can move that implied ratio by tens of percent when the mean is near zero or one, which is more than the reduction that the pooled interval seemed to exclude.
Matching the mean in a saturated score therefore leaves almost no room for a spread difference, and a ratio near one in these rows is what we would see whether or not the clamp narrows the effect.
The formality cells are the exception, and their ratios of @@form_qwen@@ for Qwen and @@form_gpt@@ for GPT-2 medium come from 100 prompts and a judge whose mean moved by only @@form_shift_lo@@ to @@form_shift_hi@@ under the add; for Qwen the ratios of the spread of the change from the unsteered score are @@form_qwen_chg@@, so the direction depends on whether the level or the change is the outcome.

The sparse-autoencoder cell is the version that matches how feature-level control is deployed.
Its ratios are listed in the last rows of the table and lie within a few percent of one, but the add moves its mean compliance only from @@sae_base@@ to between @@sae_add_lo@@ and @@sae_add_hi@@ at a KL divergence of at most @@sae_kl_hi@@ nats, so this cell says little about spread, and there is the further caveat that the encoder direction that a feature reads and the decoder direction that it writes differ, so a clamp on the feature does not fix the projection on any single direction.

{\scriptsize\setlength{\tabcolsep}{2pt}
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{2.3cm}lrrrrrrr@{}}
\caption{Matched-mean comparison of add and clamp on generated text. Compliance is the judge probability of the target pole; spreads are standard deviations over prompts. The $p$-value is the two-sided paired permutation test, Holm-adjusted over the matched rows and unadjusted (in brackets) otherwise. The rows for GPT-2 small with the plain direction are a reference and are outside the family. A dagger marks a row whose clamp level came from the second or third correction, which we added after seeing the first results.}\label{tab:main}\\
\toprule
Cell & Target & Mean add & Mean clamp & Spread add & Spread clamp & Ratio (95\% CI) & Ratio of changes & $p$ (Holm)\\
\midrule
\endfirsthead
\toprule
Cell & Target & Mean add & Mean clamp & Spread add & Spread clamp & Ratio (95\% CI) & Ratio of changes & $p$ (Holm)\\
\midrule
\endhead
@@table_main@@
\bottomrule
\end{longtable}}
"""

S5 = r"""
The clamp differs from the add in two ways: it sends each prompt to its own required strength, and it corrects every token in the prompt, which an add at the last token does not.
Two controls on the same prompts separate them.
The first, which we call own-strength, is an add whose strength for prompt $i$ is the mean correction that the clamp applies to that prompt's tokens, so it keeps the prompt-level targeting and drops the token-level correction.
The second, shuffled-strength, uses the same strengths in a random order, so it keeps the clamp's spread of strengths and drops the targeting.
A third pair, a random direction orthogonal to the concept direction with the add and the clamp at the middle target, checks that the effects are specific to the direction.

Table~\ref{tab:ctrl} gives the results at the middle target.
The random directions leave the mean within 0.06 of the unsteered level in every cell, so the effects belong to the concept direction.
Own-strength gives a spread at or below the clamp's in only @@own_le@@ cells and shuffled-strength a spread at or above the add's in @@shuf_ge@@, which is a weaker version of the order that targeting would produce.
These runs are not matched in mean, however, since own-strength lands at a higher mean than the clamp, and a higher mean compresses the spread against the ceiling of the judge.
We therefore report the controls as descriptive and make no claim about targeting.

\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{3.0cm}rrrrrrr@{}}
\toprule
Cell & Unsteered & Add & Clamp & Own-strength & Shuffled & Random add & Random clamp\\
\midrule
@@table_ctrl@@
\bottomrule
\end{tabularx}
\caption{Mean compliance with the spread in parentheses at the middle target.}\label{tab:ctrl}
\end{table}

\fig{\begin{tikzpicture}
\begin{axis}[width=8.6cm,height=6cm,xlabel={compliance (clipped log-odds of the judge probability)},ylabel={share of prompts at or below},axis lines=left,tick align=outside,tick label style={font=\footnotesize},label style={font=\small},xmin=-4.7,xmax=4.7,ymin=0,ymax=1,
 legend style={at={(1.04,0.5)},anchor=west,draw=none,font=\footnotesize},legend cell align=left]
\addplot[ghost,const plot] coordinates {@@ecdf_base@@};
\addplot[base,const plot] coordinates {@@ecdf_add@@};
\addplot[model,const plot,dashed] coordinates {@@ecdf_clamp@@};
\addplot[real,const plot] coordinates {@@ecdf_own@@};
\addplot[ghost,const plot,dashed] coordinates {@@ecdf_shuf@@};
\legend{unsteered,add,clamp,own-strength,shuffled}
\end{axis}
\end{tikzpicture}}{Empirical distribution of per-prompt compliance at the middle target for Qwen sentiment, on the log-odds scale with probabilities clipped to [0.01, 0.99]. The add and the clamp nearly coincide, and the own-strength control sits to the right of both at a higher mean.\label{fig:ecdf}}
"""

S6 = r"""
We looked for what does explain a prompt's response, on the 200 Qwen sentiment prompts and the logit-difference effect at the middle target.
The starting projection at the last prompt token explains @@r2_last@@ of the variance of the additive effect, and the mean projection over the prompt tokens explains @@r2_mean@@ as well, so where a prompt starts on the concept direction does not predict how far the add moves it.
The prompt's baseline logit difference, which is a measure of where it starts in output space, explains @@r2_ld@@ (Spearman correlation @@sp_ld@@), and the two together explain @@r2_both@@.
Most of the variance is left over: the effect behaves as a gain that differs between prompts for reasons that none of these simple quantities captures.
A per-prompt gain also shows why the regression argument of the introduction can fail. If the response of prompt $i$ is $g_i x$ at a displacement $x$, with a gain $g_i$ independent of the starting projection $p_i$, then an add of $a$ and a clamp to $k=a+\mathbb{E}[p]$ have the same mean effect and an additive $R^2$ of zero, but the clamp's effect $g_i(k-p_i)$ has a variance larger by about $\mathbb{E}[g^2]\mathrm{Var}(p)$, so variable corrections alone can make the clamp wider at weak effects, as Figure~\ref{fig:front} shows.

The coefficient of variation of the additive effect is @@cv_add@@ at the three targets, which is the constant ratio of spread to mean seen in Figure~\ref{fig:front}.
Figure~\ref{fig:scatter} shows the same fact on generated text: compliance after either edit is only weakly related to the starting projection, with a correlation of @@r_pe_add@@ under the add.

\fig{\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.4cm,y descriptions at=edge left},width=6.3cm,height=5cm,axis lines=left,tick align=outside,
 tick label style={font=\footnotesize},label style={font=\small},ymin=-4.8,ymax=4.8,xlabel={starting projection ($\sigma$)}]
\nextgroupplot[ylabel={clipped log-odds of compliance},title={add},title style={font=\small}]
\addplot[only marks,mark=*,mark size=0.7pt,color=okB] coordinates {@@sc_add@@};
\nextgroupplot[title={clamp},title style={font=\small}]
\addplot[only marks,mark=*,mark size=0.7pt,color=okG] coordinates {@@sc_clamp@@};
\end{groupplot}
\end{tikzpicture}}{Compliance of each of the 200 Qwen sentiment prompts at the middle target against the prompt's starting projection on the concept direction at its last token, for the add (left) and the clamp (right).\label{fig:scatter}}

The logit difference is the one outcome that is not saturated, and every cell stored a calibration sweep of it on its first 100 prompts, with the per-prompt effect of each form at each strength.
Interpolating those sweeps to the strengths that reach each cell's target effects gives the ratios of Table~\ref{tab:logit}: the clamp's spread is larger than the add's at @@logit_n_gt1@@ of the @@logit_n_eval@@ targets that both forms reach, with medians of @@logit_med25@@, @@logit_med50@@ and @@logit_med75@@ at the three targets.
These are exploratory numbers from the calibration prompts, they measure the next-token effect and not generated text, and they have no intervals; the matched generated runs above are the confirmatory part of the design.

\begin{table}[H]\centering\small
\begin{tabularx}{\linewidth}{@{}lrrr@{}}
\toprule
Cell & 25\% target & 50\% target & 75\% target\\
\midrule
@@table_logit@@
\bottomrule
\end{tabularx}
\caption{Clamp-to-add ratio of the spread of the per-prompt logit effect, from the stored calibration sweeps, interpolated at the strengths that reach each target mean effect; n/a marks a target that the clamp cannot reach, and ratios within 0.03 of one are counted as ties in the text.}\label{tab:logit}
\end{table}

Two further checks on the prediction could have rescued it, and neither did.
Clamping a four-dimensional subspace spanned by the leading directions of the contrast pairs, instead of one direction, gave a spread @@sub_ratio@@ times the add's at the three targets on the logit difference, so fixing more of the starting position made the spread larger.
Repeating the first test at layers 6, 9, 12, 15 and 18 with 100 prompts, as the plan listed, gave the ratios in Table~\ref{tab:layers}; the correlation at the middle target never exceeded @@lay_rmax@@ in absolute value, and the ratio at the two higher targets lay between @@lay_lo@@ and @@lay_hi@@.

\begin{table}[H]\centering\small
\begin{tabularx}{\linewidth}{@{}lrrrr@{}}
\toprule
Layer & Ratio at 25\% & Ratio at 50\% & Ratio at 75\% & Correlation at 50\%\\
\midrule
@@table_layers@@
\bottomrule
\end{tabularx}
\caption{Clamp-to-add ratio of spreads on the logit difference by layer, Qwen sentiment. Layer 12 uses 200 prompts and the others 100.}\label{tab:layers}
\end{table}
"""

S7 = r"""
A comparison is not useful if the cheaper-looking edit does damage elsewhere.
Table~\ref{tab:side} compares the two forms at the middle target on three costs: the KL divergence from the unsteered model on neutral text, the negative log-likelihood of the continuation under the unsteered model, and the share of distinct bigrams.
The clamp's KL divergence was larger than the add's in @@kl_gt@@ cells, by a factor of @@kl_sent_lo@@ to @@kl_sent_hi@@ in the sentiment cells and @@kl_oth_lo@@ to @@kl_oth_hi@@ in the others, so the cheaper form in distribution shift depends on the concept and the target.

\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{3.4cm}rrrrrr@{}}
\toprule
Cell & KL add & KL clamp & NLL add & NLL clamp & Distinct-2 add & Distinct-2 clamp\\
\midrule
@@table_side@@
\bottomrule
\end{tabularx}
\caption{Side effects at the middle target. KL is in nats on neutral text; NLL is per token of the first 60 continuations under the unsteered model.}\label{tab:side}
\end{table}

The sentiment cells were also scored by a second classifier (a RoBERTa sentiment model trained on tweets, scored as positive minus negative probability) to check that a ratio is not a property of one judge.
Table~\ref{tab:cj} gives the ratio under each judge.
The two judges correlate at @@cj_corr_lo@@ to @@cj_corr_hi@@ across prompts, which is moderate, and the ratio moves by as much as @@cj_maxshift@@ between them; in particular the one row where the clamp looked narrowest, Qwen sentiment at the upper target, moves from the primary judge's value to near one under the second, so the nominal advantage of the clamp in that row depends on the judge.

\begin{table}[H]\centering\small
\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{3.6cm}lrrr@{}}
\toprule
Cell & Target & Ratio, primary judge & Ratio, second judge & Correlation of judges\\
\midrule
@@table_cj@@
\bottomrule
\end{tabularx}
\caption{Clamp-to-add ratio of spreads on the sentiment cells under the primary judge and a second classifier, with bootstrap 95 percent intervals, and the correlation of the two judges' scores across prompts.}\label{tab:cj}
\end{table}

Sampling adds a second source of spread.
We repeated the middle target of Qwen sentiment with temperature 0.7 and three seeds per prompt and split the variance of compliance into a part between prompts and a part within a prompt across seeds.
For the add the between-prompt variance was @@samp_add_b@@ and the within-prompt variance @@samp_add_w@@, and for the clamp they were @@samp_clamp_b@@ and @@samp_clamp_w@@.
A deployer sees the sum, and under sampling the within-prompt part dominates in both forms; the between-prompt part is smaller for the clamp, but the two arms differ in mean by 0.02 and we give no interval, so we draw no conclusion about the clamp from it.
"""

S8 = r"""
The variability of additive steering across inputs, and the finding that it tracks how coherent the activation differences are, come from \cite{tan2024} and \cite{braun2025}.
Clamping to a fixed value along a direction, with an offset, is the edit used for refusal in \cite{ace}, and the appendix of \cite{bao2026} analyses the clamp for trained steering vectors, with scaling rules similar to the add in the infinite-width limit and score grids for both forms; its remark that steering vector techniques differ little in variance concerns variance across seeds and concepts and not across prompts.
Both operators are defined side by side in \cite{bao2602}, a baseline-relative change in likelihood is used to evaluate steering in \cite{pres2024}, and a study of tool-call steering compares groups of prompts at matched overall rates and reports a group gap in call rate and not a spread across prompts \cite{chen2026}.
To our knowledge no earlier study reports the spread of the effect at a matched mean for the two forms, and our contribution is that test, an argument for its size, and a result that is mostly a warning about saturated outcome scores.
The direction comes from the difference of means used in contrastive activation addition \cite{caa}, and the add itself is the activation addition of \cite{turner2023}; evaluation of steering against simple baselines is in \cite{axbench}, whose appendix reports that clamping a sparse-autoencoder feature is on average worse than adding it on concept-steering tasks.
"""

S9 = r"""
The models have at most 1.5 billion parameters, and only one cell is above 0.5 billion, so a larger model may respond to the clamp differently.
Each cell uses one layer, and the layer scan covers only the logit metric.
Judges are automatic classifiers trained on other text, so compliance is a proxy, and the formality judge moved only a few points under steering, which leaves that cell with little signal.
Continuations are 24 to 32 tokens long, and the number of prompts is 100 in half of the cells, which limits the power to detect a ratio near 0.9.
The sparse-autoencoder result rests on one feature in one model, and that cell carries the largest weight in the pooled estimate.
Most judge scores are close to zero or one, which leaves little room for a spread difference once the means match, and an unsaturated outcome measured on the same prompts would be the experiment that settles the question; we measured the logit difference in the first test and in the calibration sweeps of every cell, which are next-token effects on 100 or 200 prompts and not generated text, and we have not run an unsaturated outcome on generated text; the second judge of the sentiment cells is also partly saturated, with @@cj_sat_lo@@ to @@cj_sat_hi@@ percent of its scores outside 0.1 to 0.9.
The cells share prompts, so the pooled interval is too narrow, and the pooled ratio should be read as descriptive.
Only 5 of the 23 matched rows pass a paired equivalence test at a margin of 0.03, so matching is a calibration rule and not a demonstration of equal means.
The own-strength and shuffled controls for the two sports cells use clamp levels from before the later corrections, and the formality cells began their calibration at a higher level than the current code would choose, so the control comparisons are descriptive.
The calibration prompts, the evaluation prompts and the sweep that sets the matching targets overlap, so none of this is a held-out confirmation.
The matching tolerance of 0.03 is the planned one, and a tighter tolerance would exclude more comparisons.
The equivalence test planned alongside it was too weak at these sample sizes to be used, so a matched row means only that the means are close, and nothing here rules out a reduction in spread.
The judges were not validated against human labels and score short fragments, they correlate only moderately, the sampling check uses one cell, and the control runs are not matched in mean.
"""

S10 = r"""
At matched mean effect, a clamp did not make steering detectably more consistent across prompts in any cell we tested, whether the outcome is the final score or its change from the unsteered score, but most of these cells score the outcome on a nearly binary scale where matching the mean fixes the spread, so the null is weak evidence in those cells.
The cells with a continuous score give mixed signs: Qwen formality is below one in all three rows (@@form_qwen@@, with unadjusted p-values of @@form_qwen_p@@) and GPT-2 medium formality is at or above one (@@form_gpt@@), and in those cells the edits move the judge score by only a few points. On the logit difference, the one outcome that is not saturated, the clamp's spread was larger than the add's at all three effects of the first test (one cell, no interval) and, in exploratory calibration sweeps, at @@logit_n_gt1@@ of @@logit_n_eval@@ targets, but the generated-text scores at the weakest target show no widening, and the starting position of a prompt explained almost none of the variance of its additive effect.
A deployer who wants a per-prompt guarantee will not get it from this study's evidence for the choice between an add and a clamp, and the source of the spread remains unidentified.
"""

BIB = r"""
\bibitem{tan2024} D.~Tan, D.~Chanin, A.~Lynch et al. Analyzing the Generalization and Reliability of Steering Vectors. arXiv:2407.12404, 2024.
\bibitem{braun2025} J.~Braun, C.~Eickhoff, D.~Krueger et al. Understanding (Un)Reliability of Steering Vectors in Language Models. arXiv:2505.22637, 2025.
\bibitem{ace} T.~Marshall, A.~Scherlis, N.~Belrose. Refusal in LLMs is an Affine Function. arXiv:2411.09003, 2024.
\bibitem{bao2026} Y.~Bao, Q.~Li, X.~Yu et al. Towards Steering without Sacrifice: Principled Training of Steering Vectors for Prompt-only Interventions. arXiv:2605.05983, 2026.
\bibitem{chen2026} Y.~Chen, V.~Siu, Y.~Liu et al. Tunable Tool-Call Rates in LLM Agents via Representation Steering. arXiv:2608.25198, 2026.
\bibitem{bao2602} Y.~Bao, X.~Zhang, J.~Chen et al. Faithful Bi-Directional Model Steering via Distribution Matching and Distributed Interchange Interventions. arXiv:2602.05234, 2026.
\bibitem{pres2024} I.~Pres, L.~Ruis, E.~Singh Lubana et al. Towards Reliable Evaluation of Behavior Steering Interventions in LLMs. arXiv:2410.17245, 2024.
\bibitem{caa} N.~Panickssery, N.~Gabrieli, J.~Schulz et al. Steering Llama 2 via Contrastive Activation Addition. arXiv:2312.06681, 2023.
\bibitem{turner2023} A.~M. Turner, L.~Thiergart, G.~Leech et al. Steering Language Models With Activation Engineering. arXiv:2308.10248, 2023.
\bibitem{axbench} Z.~Wu, A.~Arora, A.~Geiger et al. AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders. arXiv:2501.17148, 2025.
"""
