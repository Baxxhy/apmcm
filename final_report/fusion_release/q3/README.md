# Paired behavioral models

The primary behavioral endpoint is the joint distribution of any head-up, vocal and approach response during 60 seconds. States use the bit order H, V, A and range from 000 through 111. One group can contribute behaviors by multiple birds. Each of 139 groups received a natural and a control playback.

## Fit and predictions

The formal conditionals use the H → V → A factorization. Each step has an intercept, indicators for the three natural stimuli (wave control as reference), commuting and searching (after feeding as reference), log(distance / 80 m), log(group size / 8), and any preceding behaviors. The corresponding normal prior standard deviations are 2, 1.6 for each stimulus indicator, 0.75 for each context indicator, 0.65 for each log covariate and 1 for each history effect. The shared experimental-group intercept has a half-normal(0, 0.7) scale and the natural playback-track intercept a half-normal(0, 0.5) scale. The same group effect enters both stimuli of the pair and all three behavior logits. The first stage ignores both history terms, and the second stage ignores prior V. Predictions use only the fitted coefficients relevant to each stage.

The secondary Ising model normalizes the eight state energies exactly. Its context-specific two-behavior coefficients estimate conditional associations and do not require a temporal order. The original repository's Ising design, shrinkage and priors are retained. Both models reuse the Stan programs in the third-question folder. The new conditional-chain design replaces the former linear distance and partial stimulus-by-distance effects with a common log-distance slope. Each model was fitted separately inside every unique training-date set. The two date schemes share their first fold, yielding nine unique training sets per model. The full conditional-chain fit is the nineteenth job.

The new-track prediction integrates over the population distributions of a new group and a natural track using thirteen-point Gauss–Hermite quadrature. The existing-track prediction looks up the fitted training track in each posterior draw and integrates the new group only. Trials involving a track absent from training use the new-track distribution. Controls have only a group random intercept. The summaries report all observations, previously exposed natural tracks, unseen natural tracks and controls separately. The `track_seen` flag is false for controls; this category is excluded from both natural-track subsets. Dates and paired experiments remain disjoint across each validation fold.

## Reproduction

From the repository root, install the packages listed in the project's requirements and set `CMDSTAN` to the local CmdStan installation. All fits use four parallel CPU chains with 1,000 warmup steps and at least 1,000 retained samples per chain. The script extends retained draws for a fit that misses its diagnostic targets. Per-model prior, data, fit and draw provenance are stored under `results/q3_posteriors`. The full fit retains every draw. Each unique CV fit exports 250 evenly spaced draws from each chain for the probability calculations. Running these commands rebuilds the Q3 outputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B final_report/fusion_release/q3/fit_joint.py
python -B final_report/fusion_release/q3/evaluate.py
```

The published and regenerated date assignments are fixed in the fusion-plan directory. The ridge baseline uses the same original five folds, data transformation and C=0.5 from the reference package. Repetition of fixed and empirical predictions under the two target labels facilitates like-for-like row masks. The 12 date clusters, rather than 278 individual trials, form the resampling units for paired differences in prediction loss. Differences describe the finite set of test dates. A ranking change across folds or an interval including zero limits claims about generalization.

The full-chain PPC simulates each original experimental pair at its fitted common group and natural-track effects. The 32 observed cell counts comprise eight states for four stimuli. Predictions for representative conditions in `q3_scenario_probabilities.csv` instead marginalize over new groups and tracks. `q3_chain_latency.csv` combines these probabilities with pooled observed within-window conditional event times. Its RMST bounds vary the occurrence probability and condition on the estimated pooled mean time. The group-size support count is kept separate from the count at the same stimulus, context and distance.

The paired McNemar and Bayesian effects, full original Ising association estimates, hurdle intensity and fixed-effect cure-AFT scenarios, and original regenerated-fold secondary-model scores are copied from their named outputs in the previous Q3 results directory. They are supplementary analyses from that specification. The cure fraction estimates susceptibility and the actual window probability equals susceptibility times one minus the susceptible survival at 60 s. There were no observed control approaches. Pooled timing and incidence remain separate when a support cell has zero events. The old fixed-effect AFT's positive-event median predictions had larger held-date MAE than the training median for each behavior.
