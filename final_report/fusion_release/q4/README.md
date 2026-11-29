# Paired prediction and communication effectiveness

From the repository root, run the two upstream modules first, then run the fusion on CPU.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B final_report/fusion_release/q4/run.py
```

After the joint draws have been generated, `--saved` rebuilds every Q4 results table and the figure using those draws. `--results PATH` selects the input and output directory. The default is `final_report/fusion_release/results`. Full settings are 1,600 draws with seed 20261129. The 0.1 m grid runs from 5 to 200 m inclusive.

## Estimand

For each draw, simulate one new experimental group and three independent new natural tracks. Reuse the group offset for all three calls and the wave control. Reuse each stimulus's offsets across distances, activities and group-size settings. Each curve is a conditional probability for a 60-second observation. Simultaneously predicting several calls in one group represents a comparison among possible playbacks.

The signed utility difference between a natural call and matched control is based on head raising, vocalization and approach. The default utility weights are 0.20, 0.35 and 0.45. Multiply the positive part of the difference by fidelity to obtain ACE. The standardized ACE combines the three context-specific scores with weights 65/139, 38/139 and 36/139 in commuting, searching and after-feeding order. The same weights average the signed differences for Pareto comparisons. The population-mean sensitivity in `q4_population_average.csv` integrates over latent group and track heterogeneity before calculating a utility contrast. Fifteen-node Gauss–Hermite quadrature integrates each stimulus's marginal. Across all 1,600 draws the maximum change in a representative state probability using 31 nodes was 0.000106.

The primary acoustic branch samples an entire equal-weight isotonic curve for each call according to the multinomial mass of the ten possible three-block multisets. Blocks in different call types are sampled independently. The Weibull branch uses a joint draw of nine channel curves with the same arithmetic weights. Acoustic and behavioral source draws are independent across experiments. The isotonic summaries are conditional block sensitivity and new-group predictive ranges. The Weibull summaries are model-conditional posterior predictive ranges. ACE is a decision score. There is no paired observation of transmitted fidelity and group behavior.

## Decisions and evidence

Each main policy combines group size 2, 8 or 20, threshold 0.50, 0.60 or 0.70, minimum ACE 0.05, 0.08 or 0.12, and acoustic loss 0%, 5%, 10%, 15% or 20%. Under the fixed-behavior mapping only fidelity changes. In the contraction scenario, each call's eight-state probability vector is a convex mixture with the wave control. The retention fraction is the ratio of the two logistic recognition scores with scale 0.06, capped at one. The equal-utility and approach-priority comparisons use eight birds and 0%/20% acoustic loss. All three activity contexts are accompanied by the standardized calculation.

Let $G$ be the 1,951-point distance grid from 5 to 200 m. The connected decision radius is the largest $r$ in $G$ for which $F(x)\geq\tau$ and $ACE(x)\geq\kappa$ at every grid point $x\leq r$. The first failed point ends the interval, even if a later point passes. Failure at 5 m gives the empty interval, coded as 0. Passing every grid point gives a right-censored value of 200 m. Radius intervals use discrete empirical inverse-CDF quantiles. For each failing draw the constraint code records acoustic fidelity, ACE or simultaneous failure. Representative distance tables include exact field-trial counts by stimulus and context. The closest grid crossing can have zero exact observations; the radius table also reports counts within ±10 m of the median first failure. The matched control count uses the control belonging to the same natural-call experimental pair. Context-standardized observation counts pool the underlying raw records.

The Pareto objectives maximize fidelity, signed net utility and net approach probability. Eligible best-score probabilities split tied votes. A draw with no eligible call contributes to the explicit no-eligible category. `q4_radius_summary.csv` also ranks the longest nonempty radius with equal tie shares. The participation scenarios use 25%, 50% or 75% of an already responding group. A set of assumptions with fewer than one participant conditional on a response is labelled infeasible.

The baseline uses the equal-channel isotonic curve, an eight-bird group, the observed activity mix, fidelity threshold 0.50, minimum ACE 0.08 and zero acoustic loss. For Two-voice, the median decision radius is 169.6 m and the central 95% draw range is 0–172.8 m. In 5.625% of draws the call fails at 5 m. The archive contains no Two-voice playback within 10 m of this policy's median first failure. Interpreting this decision radius as a hearing distance or a vessel setback would require field calibration. Acoustic transmission and playback experiments share call types but lack common trial identifiers. The 20% loss scenario scales acoustic fidelity and has no measured decibel equivalent. Individual trajectories are unavailable to calibrate the participation fraction. [Radius estimates and local observations](../results/q4_radius_summary.csv)

## Independent verification

Each draw has 12 call-by-context outputs across three calls, three recorded activities and their standardized average. The verifier reconstructs the first failed grid index and its cause from upstream acoustic curves, behavioral parameters and saved draw sources for **435,456 radii** across the first two tiers. The third tier recalculates the published summaries from all stored indices and causes. [Verification code](../verify_decisions.py) · [Recorded coverage and error](../results/q4_independent_verification.json)

| Check | Coverage | What is compared |
|---|---|---|
| Direct reconstruction of primary policies | 16 policies × 1,600 draws × 12 outputs = 307,200 radii | The first failed index and its cause on every draw |
| Direct reconstruction of supplementary policies | 668 policies × 16 draws × 12 outputs = 128,256 radii | The same 16 draw indices for each policy, four per behavioral-model chain |
| Summary reconstruction for all policies | 684 policies × 1,600 draws × 12 outputs = 13,132,800 stored index-and-cause pairs, yielding 8,208 summary rows | Quantiles, immediate failure, right censoring, first failed constraint, tie-adjusted longest-radius ranks and field support near the crossing |

The 16 primary policies use eight birds, the default behavioral weights, minimum ACE 0.08, thresholds 0.50 or 0.70 and losses of 0% or 20%, across both propagation branches and both behavioral mappings.

## Results files

| Output in the results directory | Contents |
|---|---|
| `q4_policy.csv`, `q4_radius_summary.csv` | 684 policies, median and uncertainty range, boundary masses, first failed constraint and field support |
| `q4_scenario_scores.csv`, `q4_eligible_ranks.csv` | 50/100/150 m scores, response probabilities, signed gains, Pareto, eligible ranks and no-eligible probability |
| `q4_participants.csv`, `q4_population_average.csv` | Group participation sensitivity and population-mean comparison |
| `q4_observed_support.csv`, `q4_monte_carlo.csv` | Available field observations, simulation variation of baseline ranking estimates |
| `q4_draw_sources.npz`, `q4_metadata.json` | Input hashes, chain and iteration IDs, block selections and paired random effects |
| `q4_draw_predictions.npz` | Conditional paired and integrated population state probabilities at representative distances; sampled acoustic fidelities |
| `q4_radius_draws.npz` | Draw-wise first-failure indices and reason codes for every policy, context and call |
| `q4_decision_figure.pdf`, `q4_decision_figure.png` | Standardized median and 2.5–97.5% range for eight birds, minimum ACE 0.08, three reference scenarios |

`q4_policy.csv` identifies the first axis of the radius array. For a stored index k, k=0 is immediate failure, 1≤k≤1950 gives the first failure at grid[k] and radius grid[k−1], and k=1951 is right censoring. Constraint codes are 0 for right censoring, 1 for fidelity, 2 for ACE and 3 for both. The axes and original simulation indices are serialized in the NPZ files.
