# Production and propagation methods

Run the following commands from the repository root. The first, third and fourth read the repository data and saved parameter draws. The second regenerates all seven held-distance posteriors with the repository's `decay.stan` and requires CmdStanPy and CmdStan. The last reads the completed Q1, Q2 and Q3 result tables to produce the English paper figure.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B final_report/fusion_release/q12/permutations.py
python -B final_report/fusion_release/q12/weibull_folds.py
python -B final_report/fusion_release/q12/propagation.py
python -B final_report/fusion_release/q12/verify.py
python -B final_report/fusion_release/q12/figures.py
```

## Q1

The primary six features are Duration, F01, Fpeak, Q25, Q50 and Q75. Analysis uses Euclidean distance after standardizing each variable by its population standard deviation over the 108 records. Holdout preprocessing for the separate classification task uses training data. The permutation unit is the call label within recording day. The saved uint8 arrays contain the observed labels in row zero. The current primary and derived-feature sensitivity share the same 4,999 random permutations. To match the previous released generator at seed 20261128, the script advances the stream through the preceding 2,000 recording-day bootstrap counts. Those bootstrap counts do not enter either test statistic. The old derived-feature analysis used seed 27, 1,999 permutations and recomputed the unadjusted distances to permuted group centroids, so its dispersion test has a different null construction. The primary dispersion test permutes the observed size-adjusted centroid radii against recording-day restricted labels.

## Q2

Each of the nine raw matrices is reduced to seven column means over available values. For each withheld distance the three models fit the same six distances, and evaluation uses either all 63 held-out channel means or the 21 equally weighted arithmetic means across channels. Both scopes average errors equally over the corresponding targets. Scores by interpolation and boundary extrapolation are reported separately. The isotonic fit uses effective within-distance counts as weights and the log-distance scale for interpolation. Held endpoints use the nearest fitted boundary value. The three-parameter exponential follows the reference package, including a free asymptote bounded by −1 and 0.5, an initial upper bound between 0.1 and 1, and a scale between 1 and 1,000 m. The hierarchical Weibull averages the conditional mean curves over posterior draws for prediction. Scores use deviations from empirical cell means; mean absolute errors and root mean squared errors have the scale of the correlation measure.

Seven new four-chain fits use 1,000 warmup and 1,000 retained iterations per chain. The 54 training targets in a fit comprise six distances for each of nine call-channel cells. The all-distance Weibull fit uses the earlier 4 × 1,100 archived draws in `问题2_信号衰减与有效通信距离/weibull.npz`, obtained with the same model and all 63 targets. In both files the common posterior index preserves the dependence between all nine curves. The full-data posterior is needed for distance and joint decision estimates. Model comparison exclusively uses the seven held-out fits.

Pure acoustic crossings use 4–256 m on a linear 0.1 m grid with linear interpolation within the straddling segment. A left or right boundary is recorded explicitly. Weibull intervals describe posterior uncertainty conditional on the likelihood for cell means. The isotonic intervals are exact weighted quantiles of the 10 unordered configurations obtainable by sampling three assumed source blocks per call. The CSVs omit template IDs. These ranges describe block assignment sensitivity. The common Q4 domain uses 5–200 m in steps of 0.1 m.

## Verification

The independent check reconstructs the primary test via squared pairwise Euclidean distances, regenerates label permutations and verifies recording-day counts. For Q2 it uses a separate order-constrained least-squares implementation to reconstruct every held-distance prediction and all block curves. Weibull crossing quantiles are recomputed by continuous bisection. Both error scopes, posterior provenance, all decision-grid inputs and the 4/256 m boundary treatments are checked. Output is `results/q12_verification.json`.
