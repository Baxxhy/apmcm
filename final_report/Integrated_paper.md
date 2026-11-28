# When does an African penguin call reach a responding group?

**Acoustic structure, propagation and paired playback evidence for 2026 APMCM Problem C**

## Summary

A call that travels farther need not produce a stronger behavioral response. We analyzed 108 sea-surface calls, nine propagation matrices, and 139 paired at-sea playback experiments. Peak frequency distinguished flat from modulated calls, while six shared acoustic measures gave weak classification on unseen recording dates. In the propagation study, a template-block Hill–Beta model predicted held-out distance means with RMSE 0.065, compared with 0.080 for a hierarchical Weibull. At fidelity 0.50, posterior median acoustic ranges were 74, 134 and 151 m for flat, modulated and two-voice calls. At 0.70, modulated calls had the longest median range.

Natural sounds elicited a visible response in 90 of 139 groups and wave controls in 18. The paired increase was 51.8 percentage points (95% bootstrap interval 43.2–60.4). An eight-pattern Ising model linked behavior to playback conditions. Combining its predictions with propagation draws gave median decision radii of 70, 130 and 150 m for eight commuting birds under baseline conditions. Simulating a 20% reduction in all three correlation measures reduced these radii to 45, 85 and 95 m. A second scenario in which noise also suppressed the additional behavioral response produced shorter ranges. The distance at which an experimental similarity criterion fails, the probability of a response and the reach of a management decision have distinct meanings.

![Classification recall on held-out dates, acoustic ranges at three similarity thresholds, and group behavior predictions. Whiskers in panels b and c are 95% posterior intervals. The control points in panel c are grey diamonds.](evidence_figure.png)

**Keywords**  African penguin, blocked validation, nonlinear decay, Ising model, right censoring, decision analysis.

<div class="newpage"></div>

## Contents

| Section | Question and outputs |
|---|---|
| 1. Experimental units and call structure | Shared features, nonparametric effects, date-held-out classification |
| 2. Transmission across three acoustic channels | Hill–Beta model, out-of-distance validation, criterion-specific ranges |
| 3. Behavior, intensity and the 60-second window | Paired response, eight behavior patterns, counts and conditional latency |
| 4. Communication as a decision under uncertainty | Control-adjusted benefit, connected radius, ranking and Pareto frontier |
| 5. Sensitivity, validation and conservation use | Sobol indices, independent reconstruction, design bootstrap and field implications |
| Appendix | Behavior-specific latency at 50, 100 and 150 m |

### Notation and units

| Symbol | Definition |
|---|---|
| c, d, N | Annotated call type, propagation or playback distance in metres, and observed group size |
| μ, F | Expected correlation in a single acoustic channel and the dimensionless composite fidelity |
| τ, κ | Working fidelity threshold and minimum communication-effectiveness score |
| H, V, A | Presence of head raising, vocalizing and approaching in a group during the 60 s window |
| π, p₆₀ | Susceptible fraction and probability of observable response by 60 s in the survival model |
| ΔU, ACE | Signed behavioral utility gain above wave controls and the fidelity-weighted positive gain |
| δ, q | Assumed relative reduction in acoustic fidelity and mean fraction of a responding group that participates |
| RMST | Restricted mean time to the first observed response of the specified behavior, in seconds |

The acoustic and behavioral experiments have different sampling units. Tables distinguish measured counts from fitted probabilities and test-set scores. Interval endpoints are identified as posterior or bootstrap summaries where they are reported.

<div class="newpage"></div>

## 1. Experimental units and call structure

We used Data01 for production, Data03–11 for transmission and Data02 for behavioral reception. Production records represent calls sharing recording dates, propagation measurements reuse source and received recordings, and playback conditions are paired within experiment. No common key links a production record, a received spectrum and a behavioral response. The design and acoustic measures are documented in the original data release and study. [Data release](https://zenodo.org/records/21376649) · [Experimental study](https://ore.eu/article/view/1538/version/2510)

Data01 contains 44 flat, 40 modulated and 24 two-voice calls from 16 dates. Duration, F01, peak frequency, Q50, bandwidth Q75−Q25, and quartile asymmetry (Q75+Q25−2Q50)/(Q75−Q25) were available for all calls. F02 provides a description of the second fundamental in two-voice calls; ΔF=F02−F01 is defined where both measurements exist. Pulse rate is recorded in 34 modulated and 20 two-voice calls. The three example WAV files illustrate morphology. They contribute no additional classification test units.

We used pooled-rank Kruskal–Wallis and Dunn comparisons with Holm correction, adjusted epsilon-squared and Cliff's delta. Within-date permutations provide a sensitivity test against recording-day composition. Peak frequency had H=12.276, Holm p=0.0194 and date-restricted adjusted p=0.0036. Flat versus modulated calls had Cliff's δ=0.409, with a date-bootstrap interval of 0.195–0.539. F01 gave pooled Holm p=0.0827 and date-restricted adjusted p=0.0096. The standardized six-dimensional PERMANOVA explained 5.05% of variation (p=0.0032). The bias-adjusted centroid PERMDISP also rejected equal dispersion (p=0.0288). Both location and spread therefore merit consideration.

For classification, let g be the probability of two-voice and h the conditional probability of modulated given single-voice. The vector of class probabilities is ((1−g)(1−h), (1−g)h, g). Both gates use the same six shared acoustic features. Elastic-net hyperparameters were selected inside the training dates. Bayesian gates used regularizing coefficient priors, separate date intercepts, and integration over new-date effects. Standardization used training data; no structural missingness indicator entered any predictive gate.

| Sixteen outer date folds | Accuracy | Balanced accuracy | Macro-F1 | Log loss | Two-voice recall |
|---|---:|---:|---:|---:|---:|
| Training-fold prior | 0.352 | 0.288 | 0.177 | 1.101 | 0.000 |
| Elastic-net gates | 0.463 | 0.390 | 0.336 | 1.092 | 0.000 |
| Random-forest gates | 0.407 | 0.366 | 0.364 | 1.067 | 0.125 |
| Bayesian gates | 0.324 | 0.299 | 0.297 | 1.192 | 0.167 |

For standardized peak frequency the Bayesian modulated-versus-flat log-odds coefficient was −0.746 [−1.302, −0.221]. F01’s two-voice gate coefficient was −0.859 [−1.561, −0.252]. Held-date SHAP and permutation importance both ranked peak frequency first. Retrained ablation increased log loss by 0.011, with a date-bootstrap interval crossing zero. Presence of F02 or pulse-rate annotations recovers 102/108 labels in the measurement table. This diagnostic depends on how humans measured the calls. An automatic source classifier would require independent waveform extraction and testing.

## 2. Transmission across three acoustic channels

Sound similarity to a 1 m reference was measured at 4, 8, 16, 32, 64, 128 and 256 m. Of 18,900 possible correlation measurements, 17,550 were available; all observed values fell strictly between zero and one. The three measures are spectrogram, amplitude-spectrum and amplitude-envelope correlations. The experiment used three source exemplars per call type, with comparisons between repeated recordings. Because the CSVs omit source and repetition identifiers, assigning three successive blocks of 100 rows to three exemplars is an explicit design assumption.

Within each call and channel, the Hill trend is μ(d)=L+(U−L)/[1+((d−4)/h)<sup>s</sup>]. It begins at U at 4 m and reaches the midpoint of its two asymptotes at 4+h. Template and template-by-distance random intercepts perturb the logit of the expected correlation. Conditional records have beta shapes μφ and (1−μ)φ. We used a composite likelihood: the mean raw beta log likelihood within an observed block-channel-distance combination contributes one unit. This prevents a block of 100 shared pairwise correlations from carrying 100 independent units of information. Intervals are conditional on the working block and information model. A separate crossed-repeat sensitivity analysis uses the assumed 10×10 arrangement. Entire distances were excluded in validation.

CRITIC measures channel contrast by its standard deviation times the sum of 1−|r| over other channels. The entropy score is one minus normalized entropy of the channel's block-cell shares. The normalized geometric mean of the two sets of scores gave weights 0.305, 0.266 and 0.429. For each posterior draw, log F=Σwⱼ log μⱼ. Equal weights, separate objective rules, resampled weights and template resampling provide comparisons. These weights describe the experimental measurements; penguin perceptual preferences were not measured.

| Held distance prediction, 63 cell means | RMSE | MAE | Coverage of single-record 95% intervals |
|---|---:|---:|---:|
| Hill–Beta | 0.0650 | 0.0533 | 0.969 |
| Hierarchical Weibull | 0.0805 | 0.0628 | 0.941 |
| Hierarchical exponential | 0.0994 | 0.0751 | 0.914 |
| Penalized additive smoother | 0.1314 | 0.0856 | 0.759 |
| Isotonic regression | 0.1358 | 0.0912 | 0.780 |

| Fidelity criterion | Flat range (m) | Modulated range (m) | Two-voice range (m) |
|---|---:|---:|---:|
| 0.50 | 74 [60, 90] | 134 [113, 157] | 151 [124, 182] |
| 0.60 | 51 [40, 65] | 98 [76, 120] | 111 [74, 143] |
| 0.70 | 30 [19, 42] | 58 [37, 83] | 40 [0, 85] |

Entries are posterior medians and central 95% intervals. An empty qualifying set is coded zero. At 0.70, 20.8% of the two-voice draws already failed at 4 m. At 0.50, two-voice had the greatest range in 84.1% of draws; at 0.70, modulated led in 72.7%. Integrated fidelity over 4–256 m had median areas 98.1, 130.8 and 134.2 m, respectively. The result supports a short-range disadvantage for flat calls under these measurement criteria. A frequency-resolved attenuation rate cannot be inferred from a correlation between whole signals.

## 3. Behavior, intensity and the 60-second window

Head raising (H), calling (V) and approaching (A) describe observed behaviors of a group. Different birds can perform them at different times. Response flags govern event status; durations and vocal counts measure intensity. Four flag-negative vocal latency records and five flag-negative approach records were retained as non-events. In 50 trials at least two behaviors occurred; in 48 of them the first onset times differed. Consequently the probability of observing HV within the window and the time to its first component address different questions.

On the paired 2×2 table, 74 groups responded only to a natural call, two only to the control, 16 to both and 47 to neither. The exact McNemar p value was 7.75×10⁻²⁰. The paired four-cell Bayesian model estimated a median response difference of 0.510 [0.422, 0.598]. On the full eight-pattern distribution the Jensen–Shannon divergence was 0.315 bits (9,999 within-pair swaps, p=0.0001).

The Ising model assigns each pattern b probability exp[E(b)]/Σ exp[E(b′)]. The energy sums three main terms and three pairwise interaction terms. Coefficients vary with stimulus, activity context, log distance and log group size. Gaussian priors regularize the three edges. A shared experimental-group intercept and a natural-track intercept induce additional dependence; predictions integrate them out for a new group and track. A marginal mixed logistic model describes each behavior independently as a comparison. In identical fivefold date holdouts, the eight-pattern Ising model had joint log loss 1.1097 and any-response Brier score 0.1643. The earlier Bayesian conditional chain scored 1.1200 and 0.1699. The date-bootstrap interval for the loss difference was −0.029 to 0.011. All 32 observed stimulus-by-pattern counts fell within the model's marginal posterior predictive intervals.

| Eight commuting birds, 100 m | Control | Flat | Modulated | Two-voice |
|---|---:|---:|---:|---:|
| Any response within 60 s | 0.122 | 0.582 | 0.593 | 0.623 |
| At least two behavior types | 0.008 | 0.264 | 0.292 | 0.270 |

There were four commuting modulated-call trials at 100 m and none had a recorded response. The fitted 0.593 borrows information across conditions. Reporting both makes the model's contribution visible. The sparse cells and overlapping intervals limit comparisons among natural calls.

The hurdle models use a Bernoulli gate and a zero-truncated positive count law. Vocal count had negative-binomial and Poisson alternatives and included the pre-playback vocal count. Recorded durations are integer seconds; the duration likelihood top-censors values at 60. In separate survival models, π is the latent susceptible fraction, Sᵤ(t)=exp[−(t/λ)<sup>k</sup>], S(t)=1−π+πSᵤ(t) and p₆₀=π[1−Sᵤ(60)]. Non-events contribute S(60); recorded zero-time events contribute the probability of a first response in [0, 0.5] s. RMST is the integral of S(t) from 0 to 60. A single administrative follow-up time leaves the eventual susceptible fraction sensitive to tail assumptions.

At 100 m in the commuting group, conditional vocal-onset medians were 3.29, 2.77 and 3.97 s for the three natural calls. Vocal RMST was 33.41, 34.79 and 30.22 s. Two-voice produced the shortest restricted mean in this scenario while having the longest conditional median, because more groups were predicted to call within the window. Negative-binomial and Poisson hurdle models had held-date vocal-count log losses of 1.034 and 1.037. For the three behavioral latencies, the AFT conditional medians had held-date absolute errors of 1.547, 3.218 and 6.025 s. Training-fold event medians scored 1.324, 3.001 and 6.000 s. We retain AFT to describe incidence and waiting time while using the simple median as a predictive benchmark. The appendix gives all three distances and preserves observed support.

## 4. Communication as a decision under uncertainty

For an observed pattern let u(b)=0.20H+0.35V+0.45A. Orienting, maintaining contact and recruitment receive successively higher value under the stated task preference. Let ΔU=Σu(b)[P₍call₎(b)−P₍wave₎(b)], G=max(0,ΔU) and ACE=FG. The signed contrast is also retained, so clipping losses for the decision cannot erase adverse evidence from the results. With additive utility, only the three marginal behavior probabilities enter its expectation. We evaluate the probability of multiple behaviors separately on a Pareto frontier.

Each draw uses one acoustic parameter vector for all three calls and an independently drawn behavioral parameter vector for every matched condition. Our 1,000 combinations preserve dependence among voice comparisons within each fitted module. For a labelled playback, known call type directly selects the curves. For an unlabelled hypothetical source, independent Q1 gate draws weight the three scores by P(c | shared features); the supplement also samples a single unknown type to retain classification variability. These integrations assume that propagation and playback models can be transported to the stated scenario.

Define the effective radius as the final point of a connected interval beginning at 5 m, on a 5 m grid through 200 m, meeting both F≥τ and ACE≥κ. When uniform acoustic loss is δ, F becomes (1−δ)F. The primary scenario leaves behavior unchanged. The additional response-retention scenario shrinks the call-pattern distribution toward the wave control by a ratio of smooth recognition gates. Both implementations preserve probability normalization. Significant contrasts between natural calls and waves establish excess response without calibrating the two experiments jointly.

| Median radius and 95% interval (m), N=8 commuting, κ=0.08 | Flat | Modulated | Two-voice |
|---|---:|---:|---:|
| Baseline, τ=0.50 | 70 [55, 85] | 130 [105, 155] | 150 [120, 180] |
| Stricter decision, τ=0.70 | 25 [15, 40] | 55 [35, 80] | 40 [0, 80] |
| 20% fidelity loss only, τ=0.50 | 45 [30, 55] | 85 [60, 110] | 95 [55, 130] |
| 20% loss and response retention, τ=0.50 | 40 [0, 55] | 80 [40, 105] | 85 [0, 125] |

At 100 m under baseline conditions ACE medians were 0.095, 0.156 and 0.168. Two-voice led with posterior probability 0.612 while commuting, whereas modulated led with probability 0.600 while searching. At the strict threshold in the commuting group, 99.5% of draws had no qualifying option at 100 m. A high relative rank can coexist with poor absolute coverage.

![Posterior decision summaries for eight commuting birds. Panel a shows scores, panel b uses the acoustic-loss-only scenario, panel c compares highest score and Pareto membership, and panel d reports global total-order sensitivity on posterior-mean surfaces.](../问题4_综合通信效能与生态决策/results/decision_figure.png)

## 5. Sensitivity, validation and conservation use

Conditional on at least one response, q denotes the mean responding fraction of the entire group. The unconditional expected number of participants is NqP(any), with q=0.25, 0.50 or 0.75. At N=8, q=0.50 and 100 m, expectations are 2.33, 2.37 and 2.49 birds. Individual identities were not tracked. A fraction implying fewer than one bird in a responding group is marked infeasible rather than used numerically.

The Sobol design varies the joint acoustic weight vector, behavioral preferences, fidelity threshold, ACE floor, imposed fidelity loss, group size and within-group participation. In the main acoustic-only scenario the inputs are independent groups. Preference ratios vary on a log scale and are renormalized; the three acoustic weights are drawn jointly from the template bootstrap. The design uses two base sample sizes, 1,024 and 2,048. It covers τ=0.50–0.70, κ=0.05–0.12, 0–20% acoustic loss and q=0.25–0.75. Group size is 8 or 20 to keep every participation value feasible. Results condition on the commuting posterior-mean surfaces. The posterior simulation assesses uncertainty about fitted biological parameters separately. [SALib analysis documentation](https://salib.readthedocs.io/en/latest/api/SALib.analyze.html)

For flat, modulated and two-voice calls, total-order indices for threshold were 0.681, 0.690 and 0.746, and the corresponding indices for imposed loss were 0.331, 0.332 and 0.327. Participation has no direct path to a communication radius under the decision definition. It matters substantially for expected responding headcount. Total-order indices include interactions and can sum to more than one.

Independent code reconstructed 270,000 stored ACE draws and 270,000 radius values for the representative condition from the acoustic channel and eight-pattern posteriors. The largest score discrepancy was 1.5×10⁻⁸ from floating-point storage; every grid radius matched. Recalculation also checked representative Pareto membership, ranking after eligibility, and expected counts. Checks of date-held-out classification, propagation at unseen distances, playback at unseen dates and posterior predictive replicates address different forms of validity. There are no observed end-to-end ACE labels.

As a design sensitivity analysis, we independently resampled three assumed propagation templates within each call type and 139 complete playback pairs 1,500 times. We recalculated the acoustic weights, refit plug-in Hill curves and refit a regularized fixed-effect Ising model, then standardized to the same target group. At 100 m while commuting, the three calls ranked first in 0.07%, 30.00% and 69.93% of resamples. This supports the direction of the posterior result under a distinct resampling and behavioral model. With three source exemplars per type, its quantile range has limited support.

The paired response is the most direct ecological evidence. natural calls changed visible group behavior under the playback protocol. Propagation differences support roles for call structure in communication, and the fitted response patterns provide candidate contact or recruitment functions. Differences between activity contexts are predictive associations. The supplied correlations do not identify an animal hearing threshold, a causal ship-noise dose or a safe management perimeter.

A field trial could assign a common identifier to source exemplars, at-receiver spectra, playback records and identifiable birds. Sampling matched quiet and vessel-traffic periods across the same distance bands would separate reduced audibility from reduced willingness to respond. Include multiple source levels and sea states, balance natural and control order, increase the number of independent templates and groups at 100–200 m, record the first individual and subsequent responders, and extend follow-up for latency. Candidate route or quiet-period changes in documented foraging areas could then be assessed against measured sound exposure and observed group response.

**Data and reproducibility.** The repository contains the original input names, CPU Python and Stan sources, samples, per-fold predictions and independent checks. Filenames, commands and decision assumptions appear in the bilingual analysis directory and module reports. [Underlying data](https://zenodo.org/records/21376649) · [Study protocol](https://doi.org/10.12688/openreseurope.24618.1)

<div class="newpage"></div>

## Appendix. Predicted first-response times at the three required distances

For each call and distance, an entry gives the predicted probability of that behavior in 60 s and the conditional median onset time in seconds. The support column counts the observed commuting playback records at that distance across group sizes. A dagger marks a cell in which this behavior was absent from all such records. Its numerical prediction borrows information from other conditions. Wave controls had no recorded approaches anywhere, so their conditional approach times are left undefined. Full intervals, all three contexts and 60 s restricted means accompany the source tables.

| Stimulus | Distance (m) | Support | Head raising | Vocalizing | Approaching |
|---|---:|---:|---:|---:|---:|
| Wave control | 50 | 9 | 0.11 / 1.3† | 0.04 / 6.9† | 0.02 / —† |
| Wave control | 100 | 6 | 0.07 / 1.4† | 0.04 / 7.4† | 0.01 / —† |
| Wave control | 150 | 6 | 0.06 / 1.5† | 0.04 / 7.7† | 0.01 / —† |
| Flat | 50 | 2 | 0.44 / 2.0 | 0.45 / 3.1 | 0.10 / 8.8 |
| Flat | 100 | 5 | 0.32 / 2.1 | 0.48 / 3.3 | 0.08 / 11.0† |
| Flat | 150 | 1 | 0.27 / 2.1† | 0.49 / 3.4 | 0.07 / 12.5† |
| Modulated | 50 | 4 | 0.46 / 1.9 | 0.42 / 2.5 | 0.17 / 7.9 |
| Modulated | 100 | 4 | 0.35 / 2.0† | 0.45 / 2.8† | 0.14 / 10.0† |
| Modulated | 150 | 2 | 0.29 / 2.0† | 0.46 / 2.9 | 0.12 / 11.3† |
| Two-voice | 50 | 2 | 0.38 / 2.4 | 0.51 / 3.7† | 0.16 / 9.0 |
| Two-voice | 100 | 4 | 0.28 / 2.5 | 0.54 / 4.0 | 0.13 / 11.4 |
| Two-voice | 150 | 1 | 0.22 / 2.6† | 0.56 / 4.2 | 0.11 / 12.9† |

**Checks and scope.** Four CPU chains were used throughout the new Stan fits. Q1 completed 17 full or date-held-out fits. Q2 checked 23 fits including its competing hierarchical curves and repeat sensitivity. Q3 checked six full fits and 30 date-held-out fits. All final fits had maximum R̂ below 1.01 and zero divergences. Convergence diagnostics do not remove model dependence or identify unobserved individual behavior.
