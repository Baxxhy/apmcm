# How far does a penguin call carry, and when does a group respond?

**2026 APMCM Problem C · Research draft**

## Summary

We linked three experiments by African penguin call type to examine how much acoustic similarity survives transmission and how groups respond to playback. In 139 paired trials, 90 groups responded to natural calls and 18 to wave sounds. The increase was 51.8 percentage points (95% paired bootstrap interval 43.2–60.4).

The joint profile of six acoustic measurements differed among call types (date-restricted PERMANOVA, p=0.0216). Call type accounted for 4.87% of their variation. Individual calls were difficult to classify on held-out recording dates. Giving equal weight to spectrogram, amplitude-spectrum and envelope similarity yielded acoustic ranges of **84.7 / 144.6 / 169.7 m** at the 0.50 threshold for flat, modulated and two-voice calls, respectively. At 0.70, the order of the two longer-ranging types depended on the fitted curve.

A hierarchical conditional chain estimated eight group behavior patterns within 60 s. An Ising model estimated conditional associations among behaviors. Both models had lower joint log loss than a fixed ridge chain on two date partitions of the same trials. Their joint log-loss difference remained uncertain on each partition.

We combined acoustic similarity with the positive behavioral benefit over a matched wave control. For eight birds and the observed activity mix, the median decision radii were **81.3 / 130.9 / 169.6 m**. A simulated 20% loss of similarity reduced them to **47.8 / 91.2 / 134.3 m**. When behavioral responses also moved toward the wave response, they fell to **40.4 / 83.2 / 123.7 m**. These radii apply to the specified thresholds, utility weights and predictions for a new group and natural track. Field calibration would require concurrent records of received sound, vessel noise and individual responses.

**Keywords**  African penguin, acoustic fidelity, paired playback, blocked validation, hierarchical behavior model

<div class="newpage"></div>

## Contents

| Section | Main evidence | Page |
|---|---|---|
| Summary | Main findings and conditions of interpretation | 1 |
| Contents | | 2 |
| 1. Call structure | Feature differences and classification on held-out dates | 3 |
| 2. Acoustic propagation | Held-distance validation and threshold crossings | 4 |
| 3. Paired playback | Responses to calls and waves, joint behavior patterns, waiting times and intensity | 5–7 |
| 4. Communication decisions | Decision radii, noise scenarios, Pareto analysis and field implications | 7–9 |
| Cross-question results and references | Classification errors, propagation ranges and playback validation | 10 |
| Appendix. Acoustic measurements | Feature distributions and example spectrograms | 11 |

<div class="newpage"></div>

## 1. Call structure

The archive contains 108 calls from 16 dates (Data01), transmission correlations at seven distances for three exemplars per type (Data03–11), and 139 paired playback trials across 12 dates and 28 natural tracks (Data02) [1]. Call type connects the experiments. There is no common trial identifier.

Duration, first fundamental frequency (F01), peak frequency and three spectral quartiles were recorded for all 44 flat, 40 modulated and 24 two-voice calls. Second fundamentals and pulse rates were summarized where measurable. The appendix illustrates each type with one recording.

Peak frequency was higher in flat than modulated calls (two-sided Mann–Whitney test, rank-biserial effect 0.409, p=0.0244 after Holm correction across 19 pairwise tests). PERMANOVA [2] tested differences in the six-dimensional profile using Euclidean distances after standardization. PERMDISP [3] tested dispersion using distances to observed class centroids scaled by √[n/(n−1)], where n is class size. Both tests restricted permutations to recording date.

**Table 1. Multivariate differences and dispersion under the primary and sensitivity analyses.**

| Space and implementation | Permutations | Pseudo-F | Permutation p | R² | Dispersion p |
| --- | --- | --- | --- | --- | --- |
| Raw six · primary | 4,999 | 2.6884 | 0.0216 | 0.0487 | 0.1740 |
| Derived six · sensitivity | 4,999 | 2.7944 | 0.0032 | 0.0505 | 0.0288 |
| Derived six · legacy | 1,999 | 2.7944 | 0.0025 | 0.0505 | 0.0520 |

In Table 1 the primary R² is the fraction of total variation associated with call type. Blocking defines the permutation reference distribution. The derived space replaces Q25 and Q75 with interquartile bandwidth and quartile asymmetry. The legacy dispersion test recomputed unadjusted centroid distances after each shuffle.

### Cross-date identification

Following the rationale for temporal blocking [4], we used five fixed folds that held out entire recording dates. Scaling used training data. Models included a training-frequency prior, ridge multinomial regression, shrinkage linear discriminant analysis (LDA) and a random forest. A Bayesian multinomial logit referenced flat calls, with N(0, 1.5²) intercept and N(0, 0.75²) standardized coefficient priors. We scored posterior mean predictive probabilities.

**Table 2. Classification of held-out calls. Recalls follow flat, modulated and two-voice order.**

| Model | Accuracy | Bal. acc. | Macro-F1 | Log loss | Recall F / M / T |
| --- | --- | --- | --- | --- | --- |
| Training prior | 0.361 | 0.300 | 0.234 | 1.081 | 0.75 / 0.15 / 0.00 |
| Ridge | 0.324 | 0.288 | 0.282 | 1.220 | 0.43 / 0.35 / 0.08 |
| Shrinkage LDA | 0.352 | 0.305 | 0.294 | 1.174 | 0.52 / 0.35 / 0.04 |
| Random forest | 0.398 | 0.365 | 0.362 | 1.101 | 0.45 / 0.47 / 0.17 |
| Bayesian multinomial | 0.306 | 0.266 | 0.255 | 1.162 | 0.43 / 0.33 / 0.04 |

In Table 2 the forest recognized four of 24 two-voice calls. Full-data posterior log-odds coefficients per standard deviation were -0.71 [-1.24, -0.21] for peak frequency (modulated vs flat) and -0.60 [-1.22, -0.04] for F01 (two-voice vs flat), reported as medians and 95% credible intervals.

<div class="newpage"></div>

## 2. Acoustic propagation

For each call type and channel, we averaged correlations with a 1 m reference at 4, 8, 16, 32, 64, 128 and 256 m. For channel means ȳ<sub>k</sub> and valid counts n<sub>k</sub>, the isotonic fit minimizes Σ<sub>k</sub> n<sub>k</sub>(ȳ<sub>k</sub>−μ<sub>k</sub>)² subject to μ<sub>1</sub> ≥ ⋯ ≥ μ<sub>7</sub>. We interpolate in log₂ distance and average the three fitted channels to obtain F(d).

The hierarchical Weibull curve is μ(d) = a exp{−ln(2)[(d−4)/h]<sup>s</sup>}, where a is similarity at 4 m, h is the additional distance to half that level and s controls shape. Initial levels and half-ranges partially pool within channel. The likelihood uses logit-transformed cell means. We also fit an exponential with an asymptote. Each fold withheld one distance from all three fits. At a held endpoint, isotonic prediction carries the nearest fitted level forward or backward.

**Table 3. Held-distance MAE / RMSE. Each column compares models on the same targets.**

| Model | 63 channel means | 21 fused means | 15 interior fused | 6 endpoint fused |
| --- | --- | --- | --- | --- |
| Isotonic | 0.0911 / 0.1353 | 0.0871 / 0.1277 | 0.0568 / 0.0682 | 0.1630 / 0.2133 |
| Weibull | 0.0627 / 0.0805 | 0.0567 / 0.0726 | 0.0519 / 0.0630 | 0.0689 / 0.0923 |
| Exponential | 0.0815 / 0.1123 | 0.0715 / 0.1025 | 0.0535 / 0.0635 | 0.1168 / 0.1633 |

For the 21 fused targets, the six held endpoints accounted for 95.6% of the total squared-error difference (isotonic minus Weibull). RMSEs (isotonic / Weibull) were 0.0682 / 0.0630 at interior targets and 0.2133 / 0.0923 at endpoints. We use isotonic crossings to describe the measured gradient and Weibull as the parametric prediction comparison. R(τ) is the farthest distance in [4, 256] m with F(d) ≥ τ.

**Table 4. Acoustic ranges at three similarity thresholds. Brackets give central 95% ranges.**

| Threshold | Curve | Flat (m) | Modulated (m) | Two-voice (m) |
| --- | --- | --- | --- | --- |
| 0.50 | Isotonic | 84.7 [72.6, 94.8] | 144.6 [129.9, 176.3] | 169.7 [166.6, 172.9] |
| 0.50 | Weibull | 104.5 [89.5, 120.4] | 147.0 [126.0, 173.1] | 160.0 [134.1, 193.2] |
| 0.60 | Isotonic | 62.6 [38.8, 74.3] | 109.1 [90.1, 148.1] | 141.3 [139.4, 142.9] |
| 0.60 | Weibull | 73.0 [60.2, 86.8] | 104.2 [86.7, 123.5] | 105.2 [85.0, 128.4] |
| 0.70 | Isotonic | 35.4 [18.8, 54.1] | 77.5 [37.7, 115.7] | 79.2 [13.3, 95.0] |
| 0.70 | Weibull | 41.9 [31.8, 53.4] | 62.0 [47.5, 77.0] | 51.0 [34.1, 68.3] |

Exemplar identifiers are missing from the CSVs. Treating consecutive blocks of 100 rows as exemplars gives 27 ordered bootstrap outcomes and ten count vectors. Each vector has probability at least 1/27, so the isotonic ranges span all ten configurations under this assumption. Weibull ranges are conditional posterior intervals. At 0.70 the modulated and two-voice ordering changes with the curve. The thresholds quantify signal similarity. Penguin hearing sensitivity requires direct measurement.

<div class="newpage"></div>

## 3. Paired playback

Within 60 s, 74 groups responded only to natural sound, two only to waves, 16 to both and 47 to neither (exact McNemar p=7.7e-20). A paired Bayesian four-cell model estimated an increase of 51.0 [42.2, 59.8] percentage points (median and 95% credible interval). Different birds in a group could contribute different behaviors.

### Eight-state prediction

For head raising (H), vocalizing (V) and approaching (A), the chain factors the pattern probability as P(H|x)P(V|H,x)P(A|H,V,x). Each logit includes stimulus, activity, log(d/80), log(N/8), previous behaviors where applicable, a shared group intercept and a natural-track intercept for call playback. Fixed effects have zero-centered normal priors (SD 0.65–2.0). Group and track SDs have half-normal priors (scales 0.7 and 0.5). The factorization permits inference without timing the sequence of behaviors. Adding stimulus-specific distance slopes increased the ridge chain’s published-partition loss for all six orders (1.1284 to 1.1499 for H–V–A).

For b=(H,V,A), the Ising model gives relative probability exp(θᵀb + J<sub>HV</sub>HV + J<sub>HA</sub>HA + J<sub>VA</sub>VA). For eight commuting birds hearing a two-voice call at 100 m, the H–V log odds ratio at fixed approach status and group and track effects was 1.02 [0.11, 1.96] (median and 95% credible interval).

**Table 5. Partition sensitivity analysis on the same 139 pairs. Lower scores indicate better prediction.**

| Date partition | Model | Loss, new track | Loss, reuse if seen | Joint Brier, new | Any Brier, new |
| --- | --- | --- | --- | --- | --- |
| Published | Empirical | 1.1400 | 1.1400 | 0.5220 | 0.1847 |
| Published | Ridge chain | 1.1284 | 1.1284 | 0.5041 | 0.1705 |
| Published | Hierarchical chain | 1.0912 | 1.0899 | 0.4931 | 0.1629 |
| Published | Ising | 1.0797 | 1.0789 | 0.4853 | 0.1564 |
| Regenerated | Empirical | 1.1514 | 1.1514 | 0.5257 | 0.1872 |
| Regenerated | Ridge chain | 1.1604 | 1.1604 | 0.5165 | 0.1808 |
| Regenerated | Hierarchical chain | 1.1196 | 1.1171 | 0.5044 | 0.1712 |
| Regenerated | Ising | 1.1080 | 1.1058 | 0.4964 | 0.1645 |

Mean joint log loss scores the observed eight-state pattern. Brier scores evaluate the full distribution or any response. The published and regenerated date partitions reassign 44 pairs after fold-label matching. Both integrate over new groups. The new-track rule integrates over track effects for every test trial. The reuse rule conditions on tracks heard in training (113 and 114 natural test presentations, respectively). The ridge chain and empirical baseline reverse order.

Under the new-track rule, Ising minus hierarchical-chain joint loss was -0.0116 [-0.0333, 0.0090] on the published partition and -0.0116 [-0.0330, 0.0099] on the regenerated partition (95% intervals from resampling the 12 dates’ fixed out-of-fold losses). Ising also had lower any-response Brier scores on each partition. The chain supplies matched behavioral contrasts and Ising describes associations.

<div class="newpage"></div>

### Behavior probabilities and waiting time

**Table 6. Posterior mean pattern probabilities for eight commuting birds at 100 m.**

| Stimulus | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 | Trials |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Waves | 0.885 | 0.008 | 0.032 | 0.001 | 0.064 | 0.002 | 0.008 | 0.001 | 6 |
| Flat | 0.438 | 0.004 | 0.222 | 0.009 | 0.110 | 0.004 | 0.187 | 0.026 | 5 |
| Modulated | 0.466 | 0.020 | 0.164 | 0.027 | 0.117 | 0.018 | 0.121 | 0.067 | 4 |
| Two-voice | 0.427 | 0.015 | 0.275 | 0.039 | 0.060 | 0.008 | 0.117 | 0.058 | 4 |

Binary columns represent H, V and A in that order. “Trials” counts observations at that distance, stimulus and activity across group sizes. All four commuting groups exposed to modulated calls at 100 m showed no recorded response. The model pools information across trials to estimate probabilities at that setting.

Let p be the probability of an event by 60 s and m its mean time among those responding by 60 s. The 60 s restricted mean waiting time, E[min(T,60)], is pm+(1−p)60. We combine chain probabilities with pooled observed m values of 2.21 / 4.69 / 10.13 s for head raising, vocalizing and approaching, respectively. Nine latency entries with negative event flags were coded as non-events.

**Table 7. Each behavior cell gives event probability / restricted mean waiting time in seconds for eight commuting birds over 60 s. Observed counts span all group sizes.**

| Call | Distance (m) | Head-up | Vocal | Approach | Trials | H/V/A events |
| --- | --- | --- | --- | --- | --- | --- |
| Flat | 50 | 0.44 / 34.6 | 0.44 / 35.7 | 0.06 / 57.0 | 2 | 1/1/1 |
| Flat | 100 | 0.33 / 41.1 | 0.44 / 35.5 | 0.04 / 57.8 | 5 | 2/2/0 |
| Flat | 150 | 0.27 / 44.5 | 0.45 / 35.2 | 0.04 / 58.2 | 1 | 0/1/0 |
| Modulated | 50 | 0.43 / 34.9 | 0.37 / 39.3 | 0.18 / 51.2 | 4 | 3/2/2 |
| Modulated | 100 | 0.32 / 41.3 | 0.38 / 39.0 | 0.13 / 53.4 | 4 | 0/0/0 |
| Modulated | 150 | 0.27 / 44.6 | 0.38 / 38.8 | 0.11 / 54.4 | 2 | 0/1/0 |
| Two-voice | 50 | 0.34 / 40.1 | 0.48 / 33.4 | 0.16 / 51.9 | 2 | 1/0/1 |
| Two-voice | 100 | 0.24 / 45.9 | 0.49 / 32.9 | 0.12 / 54.0 | 4 | 2/2/1 |
| Two-voice | 150 | 0.20 / 48.7 | 0.50 / 32.5 | 0.10 / 55.0 | 1 | 0/1/0 |

A supplementary fixed-effect mixture-cure Weibull model separates susceptibility π from 60 s incidence π[1−S<sub>u</sub>(60)], where S<sub>u</sub> is survival among susceptible groups. Held-date MAEs for time among responders, compared with the training median, were HeadsUp 1.55 vs 1.32, Vocal 3.22 vs 3.00, Approach 6.02 vs 6.00 (seconds). The 60 s observation window weakly constrains long-term susceptibility.

<div class="newpage"></div>

### Response intensity

A hierarchical hurdle model combines the chance of positive intensity with a zero-truncated negative binomial distribution for positive values. Durations were recorded in integer seconds and capped at 60 s. The vocal count model includes pre-playback calls. Table 8 averages over both zero and positive outcomes.

**Table 8. Posterior medians of expected intensity for eight commuting birds at 100 m with zero pre-playback calls.**

| Stimulus | Head-up duration (s) | Vocal calls | Approach duration (s) |
| --- | --- | --- | --- |
| Waves | 1.21 | 0.09 | 0.48 |
| Flat | 6.70 | 1.31 | 2.93 |
| Modulated | 8.75 | 1.70 | 5.03 |
| Two-voice | 7.35 | 1.52 | 5.81 |

Held-date vocal count log losses were 1.034 and 1.037 for the negative binomial and Poisson hurdle models, respectively. No wave-control group approached, so those trials supply no observed time to approach among responders.

## 4. Communication decisions

For a call type <i>c</i>, activity <i>s</i>, distance <i>d</i> and group size <i>N</i>, write <i>b</i> = (H,V,A) for a group behavior pattern. We assign utility <i>u</i>(<i>b</i>) = 0.20H + 0.35V + 0.45A. The weights express the relative value assigned to orientation, vocal contact and possible recruitment. Summing over all eight patterns gives <i>U</i><sub>c</sub> = Σ<sub>b</sub> <i>u</i>(<i>b</i>) <i>P</i><sub>c</sub>(<i>b</i> | <i>s,d,N</i>). The wave control gives <i>U</i><sub>0</sub> at the same settings. We define Δ<i>U</i> = <i>U</i><sub>c</sub> − <i>U</i><sub>0</sub> and **ACE = <i>F</i><sub>c</sub>(<i>d</i>) max(0, Δ<i>U</i>)**. ACE weights a predicted behavioral gain by acoustic similarity. The separate propagation and playback experiments supply no observations of a joint success event.

Each of 1,600 simulations samples a full propagation curve independently of the behavioral parameter draw. Within a draw, all stimuli share a single simulated group intercept. Each natural stimulus has its own new track intercept, reused across activities and distances. Waves have none. A separate population-average analysis integrates the random effects before taking the contrast.

We first compute ACE within each activity, then average using the observed mix of 65/139 commuting, 38/139 searching and 36/139 after feeding. On the 5–200 m grid in 0.1 m steps, the **decision radius** is the greatest distance <i>r</i> for which every grid point from 5 m through <i>r</i> meets both <i>F</i> ≥ τ and ACE ≥ κ. Failure at 5 m gives an empty interval coded as 0. If all points pass, the radius is right-censored at 200 m.

<div class="newpage"></div>

### Decision radii under acoustic loss

For a group of eight, Table 9 and Figure 1 use the observed activity mix, equal acoustic weights and κ = 0.08. The reference fidelity threshold is τ = 0.50 and the strict threshold is 0.70. Isotonic ranges combine assumed-block variation with predicted differences among new groups and tracks. Weibull ranges propagate posterior uncertainty conditional on both models and the same prediction target.

**Table 9. Model-based decision radius (m), median and central 95% simulation range.**

| Scenario | Flat (m) | Modulated (m) | Two-voice (m) |
| --- | --- | --- | --- |
| Reference / isotonic | 81.3 [0.0, 92.1] | 130.9 [0.0, 162.2] | 169.6 [0.0, 172.8] |
| Reference / Weibull | 100.5 [0.0, 118.0] | 138.7 [0.0, 169.1] | 153.9 [0.0, 191.2] |
| Strict / isotonic | 35.3 [0.0, 54.0] | 73.2 [0.0, 115.6] | 79.2 [0.0, 94.9] |
| Strict / Weibull | 40.9 [0.0, 52.8] | 60.3 [0.0, 76.1] | 49.7 [0.0, 67.8] |
| 20% loss / acoustic only | 47.8 [0.0, 69.8] | 91.2 [0.0, 125.0] | 134.3 [0.0, 136.3] |
| 20% loss / contraction | 40.4 [0.0, 66.6] | 83.2 [0.0, 125.0] | 123.7 [0.0, 136.3] |

Under the baseline, 7.2%/4.3%/5.6% of draws failed at 5 m for flat, modulated and two-voice calls, respectively. This accounts for the zero lower limits. The two-voice median of 169.6 m falls in a sparsely sampled region with no two-voice playbacks within 10 m of its median first failure.

For a fractional acoustic loss δ we set <i>F</i>′ = (1−δ)<i>F</i>. One scenario holds behavior fixed. In the other, the eight-state probability for each pattern becomes <i>P</i><sub>0</sub> + η(<i>P</i><sub>c</sub> − <i>P</i><sub>0</sub>), with η = min{1, <i>h</i>(<i>F</i>′,τ)/<i>h</i>(<i>F</i>,0.50)} and <i>h</i>(<i>f,t</i>) = logistic[(<i>f</i>−<i>t</i>)/0.06]. At 100 m the 20% loss with behavioral contraction shifts median any-response probabilities from 0.592 / 0.557 / 0.615 to 0.250 / 0.358 / 0.466. The logistic scale of 0.06 is assumed. Converting the 20% similarity loss to decibels requires measured noise exposure.

![Figure 1. Decision radii for a new group and natural track. Points and lines show medians and central 95% simulation ranges. An interval reaching zero includes draws that failed at 5 m.](fusion_release/results/q4_decision_figure.png)

<div class="newpage"></div>

### Ranking, trade-offs and field use

Table 10 compares the three calls for eight birds at 100 m, τ = 0.50, κ = 0.08 and no simulated loss. P(best score) gives each winner a fractional vote in a tie, before screening for eligibility. A call is on the Pareto front if no alternative matches or improves all three objectives and strictly improves at least one. The objectives are fidelity, signed net utility and net approach probability. Approach contributes to two objectives.

**Table 10. Predictions at 100 m. Triplets give flat, modulated and two-voice values, in order.**

| Activity | P(any) | ACE | P(best score) | P(Pareto) |
| --- | --- | --- | --- | --- |
| Commuting | 0.56 / 0.52 / 0.57 | 0.084 / 0.120 / 0.150 | 0.07 / 0.33 / 0.59 | 0.26 / 0.61 / 0.96 |
| Searching | 0.66 / 0.62 / 0.69 | 0.103 / 0.155 / 0.183 | 0.05 / 0.34 / 0.61 | 0.23 / 0.61 / 0.96 |
| After feeding | 0.59 / 0.56 / 0.62 | 0.092 / 0.134 / 0.168 | 0.07 / 0.33 / 0.60 | 0.25 / 0.61 / 0.96 |
| Standardized | 0.59 / 0.56 / 0.61 | 0.091 / 0.133 / 0.163 | 0.06 / 0.34 / 0.60 | 0.24 / 0.61 / 0.96 |

At the strict threshold of 0.70 in the standardized mix, two-voice was on the Pareto front in 96.1% of draws and had the highest unscreened score in 59.9%. It was an eligible winner in 0.0%. In 97.1% of draws no call passed both cutoffs. Only five modulated-call trials took place at 100 m across activities, including none during searching. The searching estimates therefore rely on shared slopes and on information from other activities.

If fraction <i>q</i> of the birds participates in an already responding group, expected participation is <i>Nq</i>P(any). With <i>N</i> = 8, <i>q</i> = 0.50 and the standardized baseline at 100 m, the median expectations were 2.37 / 2.23 / 2.46 birds. Individual tracks would be needed to estimate <i>q</i>.

### Numerical verification

Independent reconstruction from upstream draws covered 19 core policies at all 1,600 draws (364,800 radii) and the other 665 policies at 16 draws each, four per chain (127,680 radii). Both tiers included 12 call-by-context combinations, totalling 492,480 radii. For all 684 policies, saved first failures and cause codes supplied an additional check on every one of the 8,208 radius summaries.

Maximum R-hat was 1.0036 for the Bayesian classifiers, 1.0047 for the seven Weibull validation fits and 1.0095 across 19 joint behavior fits. Minimum bulk and tail ESS across the latter were 449 and 470, with zero divergences. For best-score frequencies at representative distances, the largest Monte Carlo standard error was 1.25 percentage points and the largest split-half difference was 4.38 points.

### Field interpretation

The paired trials support a group response to natural calls above waves. Contact and recruitment are plausible functions identified in the original field study [5]. Differences in approach among the three natural call types remain uncertain. A vessel setback or an auditory range would need field calibration. Independent tracks, received spectra, vessel noise, sea state and individual response times should be recorded together, especially in the sparsely sampled 100–200 m range.

<div class="newpage"></div>

## Cross-question results and references

Figure 2 shows where classification errors occur, how the acoustic ranges depend on the fitted curve, and how joint predictive loss changes when the same playback dates are repartitioned.

![Figure 2. A. Random-forest predictions on held-out recording dates. Counts are shaded by observed-class proportion. B. Acoustic threshold ranges with isotonic block-sensitivity and model-conditional Weibull intervals. C. Joint playback log loss for the new-track target on two partitions of the same dates.](fusion_release/results/fusion_evidence.png)

### References

[1] Thiebault A. African penguins sea-surface vocalisations and playback experiment at sea. Zenodo, v1, 2026. Accessed November 29, 2026. [doi.org/10.5281/zenodo.21376649](https://doi.org/10.5281/zenodo.21376649).

[2] Anderson MJ. A new method for non-parametric multivariate analysis of variance [J]. *Austral Ecology*, 2001, 26, 32–46. [Article](https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x).

[3] Anderson MJ. Distance-based tests for homogeneity of multivariate dispersions [J]. *Biometrics*, 2006, 62, 245–253. [Article](https://doi.org/10.1111/j.1541-0420.2005.00440.x).

[4] Roberts DR, Bahn V, Ciuti S, et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure [J]. *Ecography*, 2017, 40, 913–929. [Article](https://doi.org/10.1111/ecog.02881).

[5] Thiebault A, Huetz C, Aubin T, Pichegru L, Carpenter-Kling T, McInnes A, Charrier I. Contact and recruit – the importance of acoustic communication in the foraging strategy of a flightless seabird [J]. *Open Research Europe*, 2026, 6, article 343, version 1. [Article](https://doi.org/10.12688/openreseurope.24618.1).

<div class="newpage"></div>

## Appendix · Acoustic measurements

Table 11 gives medians, quartiles and measured counts. F02 is the second fundamental in a two-voice call. A pulse rate could be measured in a subset of the recordings. Figure 3 illustrates the acoustic measurements and three example calls.

**Table 11. Acoustic features by call type. Values are medians [first quartile, third quartile]. The final column gives measured counts in flat, modulated and two-voice order.**

| Feature | Flat | Modulated | Two-voice | n (F/M/T) |
| --- | --- | --- | --- | --- |
| Duration (s) | 0.37 [0.32, 0.43] | 0.39 [0.35, 0.45] | 0.38 [0.34, 0.46] | 44/40/24 |
| F01 (Hz) | 298.0 [266.8, 310.0] | 287.0 [271.5, 298.5] | 274.5 [263.8, 282.0] | 44/40/24 |
| Fpeak (Hz) | 916.0 [825.5, 964.2] | 831.0 [285.0, 906.8] | 829.5 [296.0, 912.8] | 44/40/24 |
| Q25 (Hz) | 537.5 [468.0, 622.2] | 501.0 [460.2, 557.2] | 495.0 [407.0, 587.2] | 44/40/24 |
| Q50 (Hz) | 908.0 [825.5, 937.0] | 864.5 [821.5, 900.0] | 844.5 [826.8, 891.5] | 44/40/24 |
| Q75 (Hz) | 1099.0 [986.0, 1195.8] | 1097.5 [1030.2, 1151.0] | 1083.0 [1018.2, 1118.8] | 44/40/24 |
| F02 (Hz) | Unmeasured | Unmeasured | 303.5 [299.8, 315.8] | 0/0/24 |
| PulseRate (pulses/s) | Unmeasured | 28.4 [21.7, 35.7] | 31.1 [27.5, 35.3] | 0/34/20 |

![Figure 3. Peak frequency in the field recordings and spectrograms of one example per call type. Spectrograms use a separate within-recording maximum, so their colors show relative intensity within each recording.](fusion_release/results/q1_acoustic_figure.png)

The analysis used Python with NumPy, pandas, SciPy, scikit-learn, Matplotlib and CmdStanPy, and CmdStan 2.36.0. The numerical release contains the scripts, model source and fixed inputs for the tables and figures. [Research code and results](https://github.com/Baxxhy/apmcm/tree/b8f42a9b7e4a3e9128701be814c839a311cea626/final_report/fusion_release).
