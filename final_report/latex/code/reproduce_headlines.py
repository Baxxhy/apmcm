"""Run from the repository root with NumPy and pandas."""
from pathlib import Path
import numpy as np
import pandas as pd

out = Path("final_report/fusion_release/results")
field = pd.read_csv(next(Path("data").glob("Data02_*.csv")))
pair = field.pivot(index="expID", columns="Type", values="ResponseYesNo")
assert pair.shape == (139, 2) and not pair.isna().any().any()
gain = (pair["call"] - pair["control"]).mean()

oof = pd.read_csv(out / "q2_oof_predictions.csv")
fused = oof.query("channel == 'equal_arithmetic'").copy()
fused["se"] = (fused.predicted - fused.observed) ** 2
errors = fused.pivot(index=["held_distance_m", "call"],
                     columns="model", values="se")
gap = errors.isotonic - errors.weibull
endpoint = gap.loc[[4, 256]].sum() / gap.sum()

# Policy 91: equal channels, 8 birds, fidelity .50, ACE .08.
with np.load(out / "q4_radius_draws.npz") as draws:
    policy = list(draws["policy_id"]).index(91)
    context = list(draws["contexts"]).index("standardized")
    first = draws["first_failure"][policy, :, context].astype(int)
    grid = draws["distance_m"]
    radius = np.where(first == 0, 0, grid[np.maximum(first - 1, 0)])
    median = np.quantile(radius, .5, axis=0, method="inverted_cdf")

print(round(100 * gain, 1), round(100 * endpoint, 1), median)
