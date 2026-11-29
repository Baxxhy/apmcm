"""Recalculate Q1 on the six original measurements and Q2 on every three-block multiset."""
from argparse import ArgumentParser
from itertools import combinations_with_replacement
from math import factorial, prod
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import csv
import io
import sys
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def raw_six(repo, out):
    sys.path.insert(0, str(repo / "问题1_叫声特征与分类"))
    import call_features
    import permanova

    original = ["Duration", "F01", "Fpeak", "Q25", "Q50", "Q75"]
    call_features.FEATURES = original
    permanova.FEATURES = original
    with TemporaryDirectory() as tmp:
        permanova.OUT = Path(tmp)
        permanova.run()
        results = pd.read_csv(Path(tmp) / "multivariate.csv")
    results["seed"] = call_features.SEED
    results["features"] = ",".join(original)
    results.to_csv(out / "raw_six_multivariate.csv", index=False)


def block_curves(repo, out, support):
    distances = np.array([4., 8., 16., 32., 64., 128., 256.])
    grid = np.geomspace(4., 256., 2001)
    all_points = []
    for s, call in enumerate(["flat", "mod", "tv"]):
        raw = [pd.read_csv(next((repo / "data").glob(f"Data{3 + s + 3*j:02d}_*.csv"))).to_numpy()
               for j in range(3)]
        blocks = np.stack(raw).reshape(3, 3, 100, 7)
        for ordered in combinations_with_replacement(range(3), 3):
            counts = np.bincount(ordered, minlength=3)
            multiplicity = factorial(3) // prod(factorial(int(v)) for v in counts)
            selected = blocks[:, ordered].reshape(3, 300, 7)
            n = np.isfinite(selected).sum(axis=1)
            mean = np.divide(np.nansum(selected, axis=1), n, out=np.full(n.shape,np.nan), where=n>0)
            domain_ok = (n[:, -1] > 0).all()
            if domain_ok:
                pred = []
                for mu, size in zip(mean, n):
                    present = size > 0
                    model = IsotonicRegression(increasing=False, out_of_bounds="clip")
                    model.fit(np.log2(distances[present]), mu[present], sample_weight=size[present])
                    pred.append(model.predict(np.log2(grid)))
                f = np.mean(pred, axis=0)
            for tau in [.5, .6, .7]:
                d, status = np.nan, "terminal_unsupported"
                if domain_ok:
                    passing = np.flatnonzero(f >= tau)
                    if not len(passing):
                        status = "below_4"
                    elif passing[-1] == len(grid)-1:
                        d, status = grid[-1], "at_least_256"
                    else:
                        k = passing[-1]
                        d = np.interp(tau, f[k:k+2][::-1], grid[k:k+2][::-1])
                        status = "observed_domain"
                all_points.append([call,tau,*counts,multiplicity,multiplicity/27,d,status])
    frame = pd.DataFrame(all_points, columns=["call","threshold","n1","n2","n3","ordered_multiplicity",
                                             "weight","crossing_m","status"])
    frame.to_csv(out / "isotonic_block_support.csv",index=False)
    with ZipFile(support) as archive:
        saved = pd.read_csv(io.BytesIO(archive.read("results/q2_threshold_ranges.csv")))
    summary = []
    for (call,tau), group in frame.groupby(["call","threshold"],sort=False):
        weights = group.groupby("status").weight.sum()
        finite = group[group.status == "observed_domain"]
        assert len(group) == 10 and np.isclose(group.weight.sum(),1)
        assert len(finite) == len(group)  # true for these supplied data; no censored mass
        support_points = finite.sort_values("crossing_m")
        weights_cdf = support_points.weight.cumsum().to_numpy()
        low, high = support_points.crossing_m.to_numpy()[np.searchsorted(weights_cdf, [.025,.975])]
        record = saved[(saved.call_type==call)&(saved.threshold==tau)&(saved.weighting=="equal")].iloc[0]
        assert np.allclose([low, high],[record.block_sensitivity_low_m,record.block_sensitivity_high_m])
        equal = group[(group.n1==1)&(group.n2==1)&(group.n3==1)].iloc[0]
        assert np.isclose(record.distance_m, equal.crossing_m)
        summary.append([call,tau,low,high,*(weights.get(k,0) for k in
              ["below_4","at_least_256","terminal_unsupported"]),record.distance_m,
              record.omit_block1_m,record.omit_block2_m,record.omit_block3_m])
    pd.DataFrame(summary,columns=["call","threshold","exact_p025_m","exact_p975_m",
                 "mass_below_4","mass_at_least_256","mass_unsupported_terminal","point_m",
                 "zip_drop1_m","zip_drop2_m","zip_drop3_m"]).to_csv(out / "isotonic_block_summary.csv",index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("repo",type=Path)
    parser.add_argument("support",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    raw_six(args.repo.resolve(), args.out)
    block_curves(args.repo.resolve(), args.out, args.support)
