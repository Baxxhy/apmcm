# How far does a penguin call carry, and when does a group respond?

**2026 APMCM Problem C · Research draft**

## Summary

We linked three experiments on African penguins by call type to ask how much information survives transmission and what visible response follows a playback. The strongest direct evidence came from paired field trials. Of 139 groups exposed to both natural calls and wave sounds, 90 responded to a natural call and 18 to waves. The increase was 51.8 percentage points (95% paired bootstrap interval 43.2–60.4).

Six shared measurements differed jointly among the three call types (date-restricted PERMANOVA p=0.0216), but call type explained only 4.87% of their variation. A classifier trained on these features had difficulty identifying single calls on new recording dates. Equally weighting spectrogram, amplitude-spectrum and envelope similarity gave acoustic ranges of **84.7 / 144.6 / 169.7 m** at a 0.50 threshold, in flat, modulated and two-voice order. At 0.70 the fitted order of the two longer-ranging types depended on the shape of the curve.

A hierarchical conditional chain estimated eight group behavior patterns within the 60-second observation window. An Ising model provided a second estimate and conditional associations among behaviors. Both had lower joint log loss than a fixed ridge chain on the two date partitions examined. The difference between the two hierarchical models remained uncertain.

We combined similarity with the positive behavioral benefit over a matched wave control. For eight birds, averaging context-specific scores over the observed activity mix gave median connected radii of **81.3 / 130.9 / 169.6 m**. A simulated 20% decrease in similarity reduced the medians to **47.8 / 91.2 / 134.3 m**. If behavior also contracted toward the wave response, they fell to **40.4 / 83.2 / 123.7 m**. These estimates concern a predicted group and playback track under defined criteria. Field calibration requires simultaneous measurements of received sound, vessel noise and individual responses.

**Keywords**  African penguin, acoustic fidelity, paired playback, blocked validation, hierarchical behavior model

<div class="newpage"></div>

## Contents

| Section | Question | Main evidence |
|---|---|---|
| 1. Call structure | Which acoustic features distinguish the calls across recording dates? | Label permutations, effect sizes and out-of-date predictions |
| 2. Acoustic propagation | How far do three aspects of the signal remain similar to the reference? | Seven held-out distances and uncertainty in threshold crossings |
| 3. Paired playback | Does the group respond, which behaviors occur, and how long does it wait? | Experiment pairs, eight-state distributions, response intensity and restricted waiting times |
| 4. Communication decisions | How do acoustic criteria, behavior and activity affect the estimated radius? | Matched contrasts, decision scores, Pareto frequencies and noise scenarios |
| Field interpretation | What should be measured before setting a management distance? | Support at individual distances and an experimental design |

### Study units

Data01 supplies 108 natural calls from 16 recording dates. Data03–11 supplies nine transmission matrices with seven measured distances and three source exemplars per call type. Data02 supplies 139 paired playback trials from 12 dates and 28 natural tracks. The three experiments lack a common trial identifier. We transfer estimates across experiments at the level of call type and match the behavioral predictions on activity, distance and group size. Distances are in metres and times in seconds. Intervals are labeled at their point of use. The source data and experimental protocol are archived together. [Data release](https://zenodo.org/records/21376649)

![Classification errors, acoustic range and validation of joint response models. Panel A shows random-forest counts, with shading by observed-class proportion. Panel B compares assumed-block ranges with conditional Weibull posterior intervals. Panel C compares new-track prediction on both date partitions.](fusion_release/results/fusion_evidence.png)

<div class="newpage"></div>

## 1. Call structure

The production dataset contains 44 flat, 40 modulated and 24 two-voice calls. Duration, first fundamental frequency (F01), peak frequency and the 25th, 50th and 75th spectral percentiles were available across all three classes. The second fundamental and pulse rate were described where acoustically measurable. The three illustrative waveforms provide examples of call structure. One recording per type gives no independent estimate of audio-classification accuracy.

Peak frequency was higher for flat than modulated calls (two-sided Mann–Whitney test with Holm correction, p=0.0244, rank-biserial effect 0.409). We tested the standardized six-dimensional feature space with Euclidean distances, shuffling labels only within recording date. For the primary dispersion test, distances to the observed class centroid were corrected by √[n/(n−1)] before restricted permutation. The following reconstruction accounts for three historical results.

| Space and implementation | Permutations | Pseudo-F | Permutation p | R² | Dispersion p |
| --- | --- | --- | --- | --- | --- |
| Raw six · primary | 4,999 | 2.6884 | 0.0216 | 0.0487 | 0.1740 |
| Derived six · sensitivity | 4,999 | 2.7944 | 0.0032 | 0.0505 | 0.0288 |
| Derived six · legacy | 1,999 | 2.7944 | 0.0025 | 0.0505 | 0.0520 |

The derived space replaces Q25 and Q75 with interquartile bandwidth and quartile asymmetry. The legacy calculation also recomputed unadjusted centroid distances after each shuffle. Only the first row describes the primary analysis. Its R² measures the fraction of variation associated with class. The limited effect explains why statistical evidence of a group difference can coexist with overlap among individual calls.

### Cross-date identification

The published five date folds were frozen by recording identifier. Each scaler learned its parameters on the training dates. We compared a training-frequency prior, ridge multinomial regression, shrinkage discriminant analysis and a fixed random forest. A supplementary multinomial logit used flat as the reference, N(0, 1.5²) intercept priors and N(0, 0.75²) standardized coefficient priors. Its posterior predictive probabilities were averaged before scoring.

| Model | Accuracy | Bal. acc. | Macro-F1 | Log loss | Recall F / M / T |
| --- | --- | --- | --- | --- | --- |
| Training prior | 0.361 | 0.300 | 0.234 | 1.081 | 0.75 / 0.15 / 0.00 |
| Ridge | 0.324 | 0.288 | 0.282 | 1.220 | 0.43 / 0.35 / 0.08 |
| Shrinkage LDA | 0.352 | 0.305 | 0.294 | 1.174 | 0.52 / 0.35 / 0.04 |
| Random forest | 0.398 | 0.365 | 0.362 | 1.101 | 0.45 / 0.47 / 0.17 |
| Bayesian multinomial | 0.306 | 0.266 | 0.255 | 1.162 | 0.43 / 0.33 / 0.04 |

The standardized modulated-versus-flat coefficient for peak frequency was -0.71 [-1.24, -0.21] (median and 95% credible interval). For F01, the two-voice-versus-flat coefficient was -0.60 [-1.22, -0.04]. Spectral position therefore merits follow-up in received recordings. Linking a particular sender's peak frequency to a particular group's response would require a shared recording identifier.

<div class="newpage"></div>

## 2. Acoustic propagation

For each call type and acoustic channel, we averaged the available correlations between a 1 m reference and received recordings at 4, 8, 16, 32, 64, 128 and 256 m. Let ȳₖ be a channel mean and nₖ its number of available correlations. The primary isotonic fit minimizes Σₖ nₖ(ȳₖ−μₖ)² subject to μ₁≥⋯≥μ₇ and interpolates linearly in log₂ distance. The composite F(d) is the arithmetic mean of the three fitted channel values. Equal weights leave the relative perceptual importance of the channels open.

The hierarchical comparison uses μ(d)=a exp{−log(2)[(d−4)/h]ˢ}. Initial level and half-range partially pool across calls in each channel. Its likelihood operates on the logit of a cell mean. A three-parameter exponential with an asymptote supplies a simpler baseline. All three models were refitted on the same six training distances in each fold. The table gives MAE / RMSE for identical targets. Isotonic extrapolation at a held endpoint uses the nearest fitted level.

| Model | 63 channel means | 21 fused means | 15 interior fused | 6 endpoint fused |
| --- | --- | --- | --- | --- |
| Isotonic | 0.0911 / 0.1353 | 0.0871 / 0.1277 | 0.0568 / 0.0682 | 0.1630 / 0.2133 |
| Weibull | 0.0627 / 0.0805 | 0.0567 / 0.0726 | 0.0519 / 0.0630 | 0.0689 / 0.0923 |
| Exponential | 0.0815 / 0.1123 | 0.0715 / 0.1025 | 0.0535 / 0.0635 | 0.1168 / 0.1633 |

Weibull had the smallest held-distance errors. Isotonic was retained as the empirical primary analysis because its crossings are tied to the neighboring measurements. We show their disagreement explicitly. R(τ) is the farthest distance in [4,256] with F(d)≥τ. The three thresholds represent working similarity requirements.

| Threshold | Curve | Flat (m) | Modulated (m) | Two-voice (m) |
| --- | --- | --- | --- | --- |
| 0.50 | Isotonic | 84.7 [72.6, 94.8] | 144.6 [129.9, 176.3] | 169.7 [166.6, 172.9] |
| 0.50 | Weibull | 104.5 [89.5, 120.4] | 147.0 [126.0, 173.1] | 160.0 [134.1, 193.2] |
| 0.60 | Isotonic | 62.6 [38.8, 74.3] | 109.1 [90.1, 148.1] | 141.3 [139.4, 142.9] |
| 0.60 | Weibull | 73.0 [60.2, 86.8] | 104.2 [86.7, 123.5] | 105.2 [85.0, 128.4] |
| 0.70 | Isotonic | 35.4 [18.8, 54.1] | 77.5 [37.7, 115.7] | 79.2 [13.3, 95.0] |
| 0.70 | Weibull | 41.9 [31.8, 53.4] | 62.0 [47.5, 77.0] | 51.0 [34.1, 68.3] |

The bracketed isotonic ranges are exact quantiles across ten assumed block configurations. The protocol has three exemplars per type, but the CSVs lack exemplar IDs. Taking each consecutive hundred rows as one block gives 27 ordered bootstrap outcomes and ten distinct count vectors. Even the least likely vector has mass 1/27, so these central 95% ranges span every configuration. Weibull brackets are conditional posterior intervals. In the strict tier the ordering of modulated and two-voice calls changes with the curve. Correlation alone cannot establish a hearing threshold or a frequency-specific cause of degradation.

<div class="newpage"></div>

## 3. Paired playback

Within 60 s, 74 groups responded only to natural sound, two only to waves, 16 to both and 47 to neither. The exact McNemar p value was 7.7e-20. A paired Bayesian four-cell model gave a risk difference of 51.0 [42.2, 59.8] percentage points. Visible response is a group-level endpoint; separate birds may raise their heads, call and approach within the same window.

### Eight-state prediction

Let H, V and A denote the three binary behaviors. The primary chain factors their joint probability as P(H|x)P(V|H,x)P(A|H,V,x). Each logit includes stimulus, activity, log(d/80), log(N/8), previous behaviors where applicable, a shared experimental-group intercept, and a natural-track intercept for call playback. Fixed coefficients have zero-centered normal priors, with standard deviations 0.65–2.0 by term. Group and track standard deviations have half-normal priors with scales 0.7 and 0.5. The order represents factorization, without imposing an observation-time ordering. In the published folds, adding stimulus-specific log-distance slopes to the fixed ridge chain changed joint log loss from 1.1284 to 1.1499 for H–V–A and increased it for all six orderings.

The Ising alternative assigns each pattern probability proportional to exp(θᵀb+θᴴⱽHV+θᴴᴬHA+θⱽᴬVA). It estimates associations conditional on the third behavior. For two-voice playback to eight commuting birds at 100 m, its H–V conditional log odds ratio was 1.02 [0.11, 1.96]. The experiment cannot identify which bird initiated the association.

| Date folds | Model | Loss, new track | Loss, reuse if seen | Joint Brier, new | Any Brier, new |
| --- | --- | --- | --- | --- | --- |
| Published | Empirical | 1.1400 | 1.1400 | 0.5220 | 0.1847 |
| Published | Ridge chain | 1.1284 | 1.1284 | 0.5041 | 0.1705 |
| Published | Hierarchical chain | 1.0912 | 1.0899 | 0.4931 | 0.1629 |
| Published | Ising | 1.0797 | 1.0789 | 0.4853 | 0.1564 |
| Regenerated | Empirical | 1.1514 | 1.1514 | 0.5257 | 0.1872 |
| Regenerated | Ridge chain | 1.1604 | 1.1604 | 0.5165 | 0.1808 |
| Regenerated | Hierarchical chain | 1.1196 | 1.1171 | 0.5044 | 0.1712 |
| Regenerated | Ising | 1.1080 | 1.1058 | 0.4964 | 0.1645 |

Loss is the mean negative log probability of the observed pattern; lower values are better. All metrics use predictions from held-out dates. “Reusable” conditions on a track only if it occurred in the training fold. New groups are integrated over in both columns. Of the 139 natural presentations, 113 on the published partition and 114 on the regenerated partition used a track that also occurred in training. The two partitions reassign 44 pairs even after matching fold labels. The fixed ridge chain and empirical baseline reverse order on log loss. For new tracks, the Ising-minus-hierarchical-chain differences were -0.0116 [-0.0333, 0.0090] and -0.0116 [-0.0330, 0.0099] (paired bootstrap by date). We use the chain for matched contrasts and Ising for associations.

<div class="newpage"></div>

### Behavior, intensity and waiting time

For eight commuting birds at 100 m, the following population-average posterior means give entire joint distributions. Columns are binary HVA patterns in that order. “Trials” counts actual trials of that stimulus and activity at 100 m, across group sizes.

| Stimulus | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 | Trials |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Waves | 0.885 | 0.008 | 0.032 | 0.001 | 0.064 | 0.002 | 0.008 | 0.001 | 6 |
| Flat | 0.438 | 0.004 | 0.222 | 0.009 | 0.110 | 0.004 | 0.187 | 0.026 | 5 |
| Modulated | 0.466 | 0.020 | 0.164 | 0.027 | 0.117 | 0.018 | 0.121 | 0.067 | 4 |
| Two-voice | 0.427 | 0.015 | 0.275 | 0.039 | 0.060 | 0.008 | 0.117 | 0.058 | 4 |

Four commuting groups heard modulated calls at 100 m, and none showed any behavior. The predicted probabilities at that condition borrow information from other groups and distances. The data release accompanying this paper reports exact group-size support as well.

Response occurrence, the time of first observed behavior and total behavioral intensity describe different outcomes. If p is the probability of an event by 60 s and m is the mean first-event time conditional on an event, the restricted mean waiting time is pm+(1−p)60. For the chain's timing summaries we use pooled observed conditional means of 2.21 / 4.69 / 10.13 s for head raising, vocalizing and approaching. Their variation across conditions was weakly predicted. Nine latency values accompanying negative event flags were treated as non-events. The table gives chain probability / restricted mean in seconds. Zero observed events in a cell are retained in the last column.

| Call | m | Head: p / s | Vocal: p / s | Approach: p / s | Trials | H/V/A events |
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

A supplementary fixed-effect mixture-cure Weibull model separates susceptibility π from actual 60 s incidence π[1−Sᵤ(60)]. Its held-date conditional-time MAEs versus the training median, in seconds, were HeadsUp 1.55 vs 1.32, Vocal 3.22 vs 3.00, Approach 6.02 vs 6.00. We retain it for sensitivity to censoring. The 60 s data only weakly constrain long-term susceptibility.

<div class="newpage"></div>

### Response intensity

A hierarchical hurdle model estimates the probability of positive intensity and its zero-truncated negative-binomial distribution. Vocal counts are integer events. The duration models use the recorded integer seconds and account for the 60 s cap. The count model includes pre-playback calls. At 100 m, for eight commuting birds with zero pre-playback calls, posterior medians of unconditional expected intensities are as follows.

| Stimulus | Head-up duration (s) | Vocal calls | Approach duration (s) |
| --- | --- | --- | --- |
| Waves | 1.21 | 0.09 | 0.48 |
| Flat | 6.70 | 1.31 | 2.93 |
| Modulated | 8.75 | 1.70 | 5.03 |
| Two-voice | 7.35 | 1.52 | 5.81 |

For vocal counts, the negative-binomial and Poisson hurdle alternatives had held-date log losses of 1.034 and 1.037. The time and intensity models supplement the joint chain. Control approaches had no observed event, so a conditional observed time for that stimulus cannot be estimated.

## 4. Communication decisions

For a matched activity s, group size N and distance d, let u(b)=0.20H+0.35V+0.45A. The weights value orientation, contact and possible recruitment, respectively. They express a decision preference. Denote expected utility by U꜀=Σᵦu(b)P꜀(b|s,d,N), its matched excess over waves by ΔU=U꜀−U₀, and the communication score by **ACE=F꜀(d) max(0,ΔU)**. Signed differences are also reported. The recordings and playbacks are separate experiments, and a distance effect is already present in the behavioral model. ACE has no observed joint success probability for calibration.

Each of 1,600 simulations selects a complete propagation curve and a behavioral parameter draw. For each draw we generate a new group's random intercept **once**, sharing it across the natural and wave stimuli. Natural-track intercepts are drawn separately; waves have none. The same draws apply across distances and activities. This estimates variation across future groups and natural stimuli. A secondary calculation integrates random effects before contrasting population-average responses.

We evaluate each activity before taking the weighted average of its ACE, with weights 65/139 commuting, 38/139 searching and 36/139 after feeding. This preserves the positive-part rule when a call's gain changes sign between activities. For each draw, the radius is the last distance before the first failure of either F≥τ or ACE≥κ, on a common 5–200 m grid at 0.1 m steps. A zero denotes failure at the first evaluated distance; 200 m is right-censored if all points pass. The position of the first failure and the local sample support are retained.

<div class="newpage"></div>

### Matched radii and acoustic-loss scenarios

The table uses a group of eight, the standardized activity mix and κ=0.08. The reference fidelity requirement is τ=0.50 and the strict requirement is 0.70. Entries are medians and central 95% simulation ranges. For isotonic transmission the ranges combine assumed-block sensitivity with behavioral posterior prediction. The Weibull comparison uses posterior predictive ranges conditional on the two models and new-group/new-track assumptions.

| Scenario | Flat (m) | Modulated (m) | Two-voice (m) |
| --- | --- | --- | --- |
| Reference / isotonic | 81.3 [0.0, 92.1] | 130.9 [0.0, 162.2] | 169.6 [0.0, 172.8] |
| Reference / Weibull | 100.5 [0.0, 118.0] | 138.7 [0.0, 169.1] | 153.9 [0.0, 191.2] |
| Strict / isotonic | 35.3 [0.0, 54.0] | 73.2 [0.0, 115.6] | 79.2 [0.0, 94.9] |
| Strict / Weibull | 40.9 [0.0, 52.8] | 60.3 [0.0, 76.1] | 49.7 [0.0, 67.8] |
| 20% loss / acoustic only | 47.8 [0.0, 69.8] | 91.2 [0.0, 125.0] | 134.3 [0.0, 136.3] |
| 20% loss / contraction | 40.4 [0.0, 66.6] | 83.2 [0.0, 125.0] | 123.7 [0.0, 136.3] |

The three baseline probabilities of failing at 5 m were 7.2%/4.3%/5.6%. A lower endpoint of zero therefore carries a specific decision meaning. Radius estimates vary across possible groups, even when the median acoustic curve at short distance lies above the threshold.

For fractional acoustic loss δ, F′=(1−δ)F. The acoustic-only scenario holds behavioral predictions fixed. In the contraction scenario the excess behavioral distribution moves toward waves by η=min{1, h(F′,τ)/h(F,0.50)}, with h(f,t)=logistic[(f−t)/0.06]. Every pattern probability is then P₀+η(P꜀−P₀). At 100 m, a 20% loss plus contraction changes the standardized any-response medians from 0.592 / 0.557 / 0.615 to 0.250 / 0.358 / 0.466 in flat/modulated/two-voice order. Thresholds, the logistic width and proportional losses are scenario assumptions.

![Connected communication radii under matched criteria, predicted for new groups and natural tracks. The assumed-block ranges reflect variation in the choice of source exemplars as well as behavioral uncertainty.](fusion_release/results/q4_decision_figure.png)

<div class="newpage"></div>

### Ranking, trade-offs and field use

The table compares eight birds at 100 m, baseline conditions and equal arithmetic acoustic weighting. Each cell lists flat / modulated / two-voice. P(best score) ranks all three ACE values with fractional credit for ties. A separate table gives eligibility, eligible winners and the probability that no call meets both criteria. Pareto membership requires that no other call match or improve all three objectives while strictly improving at least one: fidelity, signed net utility and net approach probability. Net approach also contributes to utility, so these objectives encode related preferences.

| Activity | P(any) | ACE | P(best score) | P(Pareto) |
| --- | --- | --- | --- | --- |
| Commuting | 0.56 / 0.52 / 0.57 | 0.084 / 0.120 / 0.150 | 0.07 / 0.33 / 0.59 | 0.26 / 0.61 / 0.96 |
| Searching | 0.66 / 0.62 / 0.69 | 0.103 / 0.155 / 0.183 | 0.05 / 0.34 / 0.61 | 0.23 / 0.61 / 0.96 |
| After feeding | 0.59 / 0.56 / 0.62 | 0.092 / 0.134 / 0.168 | 0.07 / 0.33 / 0.60 | 0.25 / 0.61 / 0.96 |
| Standardized | 0.59 / 0.56 / 0.61 | 0.091 / 0.133 / 0.163 | 0.06 / 0.34 / 0.60 | 0.24 / 0.61 / 0.96 |

In the standardized setting the three Pareto membership frequencies were 0.243 / 0.610 / 0.961. Several calls can be non-dominated in one draw. The uncertainty in approach limits any claim of a unique recruitment signal. At 100 m there were five modulated-call trials across all activities and none in the searching subgroup. The projection for searching is consequently sensitive to the assumed common slope and to sharing information across activities.

If a responding group has on average a fraction q of its N birds involved, the expected number participating is NqP(any). At N=8, q=0.50 and 100 m, the standardized median estimates were 2.37 / 2.23 / 2.46 birds. The result files also cover q=0.25 and 0.75; cells with Nq<1 are flagged because a responding group must contain at least one responder.

### Validation and limits

The primary independent verification reconstructs the input hashes, restricted permutation statistics, distance-fold predictions and equal-weight thresholds, experiment pairs and date membership, probability scores for all six chain orders and the matched decision calculation. All new classifier fits had maximum R-hat 1.0036. The seven Weibull validation fits had maximum R-hat 1.0047. Across 19 unique full or held-date joint-model fits, maximum R-hat was 1.0095, minimum bulk / tail effective sample sizes were 449 / 470 and no divergent transitions were recorded. At representative distances the largest Monte Carlo standard error for a best-score frequency was 1.25 percentage points; the maximum difference between two halves was 4.38 points. These checks assess numerical precision and internal consistency. The 74 checks in the earlier reference package concern its own inputs, saved predictions and calculations.

### Field interpretation

Paired trials establish a natural-sound response above waves. Two-voice calls may sustain contact at distance; a recruitment advantage remains uncertain. Future trials should balance independent tracks, activity and distance, particularly 100–200 m, and jointly record received sound, vessel noise, sea state, individual identity and response timing. Comparisons before and after rerouting vessels or reducing high-speed passages at active foraging sites would help calibrate local disturbance limits.

<div class="newpage"></div>

## Appendix · Acoustic measurements

Medians [first quartile, third quartile] and the number of measured calls are shown for each feature. F02 describes the second fundamental in two-voice calls. A missing pulse rate indicates that a pulse rate was not measured for that recording.

| Feature | Flat | Modulated | Two-voice |
| --- | --- | --- | --- |
| Duration (s) | 0.37 [0.32, 0.43], 44 | 0.39 [0.35, 0.45], 40 | 0.38 [0.34, 0.46], 24 |
| F01 (Hz) | 298.0 [266.8, 310.0], 44 | 287.0 [271.5, 298.5], 40 | 274.5 [263.8, 282.0], 24 |
| Fpeak (Hz) | 916.0 [825.5, 964.2], 44 | 831.0 [285.0, 906.8], 40 | 829.5 [296.0, 912.8], 24 |
| Q25 (Hz) | 537.5 [468.0, 622.2], 44 | 501.0 [460.2, 557.2], 40 | 495.0 [407.0, 587.2], 24 |
| Q50 (Hz) | 908.0 [825.5, 937.0], 44 | 864.5 [821.5, 900.0], 40 | 844.5 [826.8, 891.5], 24 |
| Q75 (Hz) | 1099.0 [986.0, 1195.8], 44 | 1097.5 [1030.2, 1151.0], 40 | 1083.0 [1018.2, 1118.8], 24 |
| F02 (Hz) | Unmeasured, 0 | Unmeasured, 0 | 303.5 [299.8, 315.8], 24 |
| PulseRate (pulses/s) | Unmeasured, 0 | 28.4 [21.7, 35.7], 34 | 31.1 [27.5, 35.3], 20 |

![Peak-frequency distributions in the production measurements and spectrograms of one illustrative recording for each call type. Each spectrogram is normalized to its own maximum.](fusion_release/results/q1_acoustic_figure.png)
