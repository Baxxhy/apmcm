"""在一致的验证单位上对照两个 APMCM C 题方案。输入为校验 ZIP，只读。"""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CALLS = ["flat", "mod", "tv"]
BEHAVIORS = ["HeadsUp", "Vocal", "Approach"]
PATTERNS = np.array(list(product([0, 1], repeat=3)))


def local(pattern):
    path, = ROOT.glob(pattern)
    return pd.read_csv(path)


def external(archive, name):
    with archive.open(f"results/{name}.csv") as stream:
        return pd.read_csv(stream)


def check_inputs(archive):
    meta = json.loads(archive.read("run_metadata.json"))
    for info in meta["source_members"].values():
        path = ROOT / "data" / Path(info["member"]).name
        assert sha256(path.read_bytes()).hexdigest() == info["sha256"], path
    for name, digest in meta["code_sha256"].items():
        assert sha256(archive.read(name)).hexdigest() == digest, name
    print("数据和源码哈希一致", len(meta["source_members"]), len(meta["code_sha256"]))


def compare_calls(archive):
    frame = local("data/Data01*.csv")
    truth = frame.CallType.to_numpy()
    saved = external(archive, "q1_cv_predictions").query("model == 'random_forest'")
    saved = saved.set_index("row_id").loc[frame.index]
    np.testing.assert_array_equal(saved.date, frame.Date)
    assert saved.groupby("date").fold.nunique().max() == 1
    frame["bandwidth"] = frame.Q75 - frame.Q25
    frame["asymmetry"] = (frame.Q75 + frame.Q25 - 2 * frame.Q50) / frame.bandwidth
    core = ["Duration", "F01", "Fpeak"]
    variants = {"原始": core + ["Q25", "Q50", "Q75"],
                "派生": core + ["Q50", "bandwidth", "asymmetry"]}
    result = []
    for features, columns in variants.items():
        for settings in ["仓库", "校验包"]:
            probs = np.empty((len(frame), 3))
            for fold in sorted(saved.fold.unique()):
                test = saved.fold.eq(fold).to_numpy()
                if settings == "仓库":
                    model = make_pipeline(StandardScaler(), RandomForestClassifier(
                        n_estimators=150, min_samples_leaf=3, random_state=26))
                else:
                    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=4,
                                                   max_features=0.8, random_state=20261126)
                model.fit(frame.loc[~test, columns], truth[~test])
                np.testing.assert_array_equal(model.classes_, CALLS)
                probs[test] = model.predict_proba(frame.loc[test, columns])
            predicted = np.array(CALLS)[probs.argmax(axis=1)]
            if features == "原始" and settings == "校验包":
                np.testing.assert_array_equal(predicted, saved.predicted)
            hits = ((truth == "tv") & (truth == predicted)).sum()
            result.append([features, settings, accuracy_score(truth, predicted),
                           balanced_accuracy_score(truth, predicted),
                           f1_score(truth, predicted, average="macro"),
                           log_loss(truth, probs, labels=CALLS), hits])
    print(pd.DataFrame(result, columns=["特征", "配置", "Acc", "BA", "MacroF1", "LogLoss", "TV命中/24"]))


def compare_distances(archive):
    held = local("问题2*/held_distance.csv")
    held = held[held.distance.isin([8, 16, 32, 64, 128])]
    assert held.groupby("model").size().eq(45).all()
    ext = external(archive, "q2_baseline_cv")
    assert ext.groupby("model").size().eq(9).all()
    rows = []
    for model, sub in held.groupby("model"):
        err = sub["median"] - sub.observed
        rows.append(["仓库", model, err.abs().mean(), np.sqrt(np.mean(err**2))])
    for model, sub in ext.groupby("model"):
        rows.append(["校验包", model, sub.interior_holdout_mae.mean(),
                     np.sqrt(np.mean(sub.interior_holdout_rmse**2))])
    print(pd.DataFrame(rows, columns=["来源", "模型", "MAE", "RMSE"]))


def behavior_design(frame):
    values = [frame.CallType.eq(t) for t in CALLS]
    values += [frame.Context.eq(c) for c in ["commuting", "searching"]]
    values += [np.log(frame.Distance / 80), np.log(frame.Npenguins / 8)]
    return np.column_stack(values)


def chain_prediction(train_x, train_bits, test_x):
    joint = np.ones((len(test_x), 8))
    for j in range(3):
        augmented = np.column_stack([train_x, train_bits[:, :j]])
        fit = LogisticRegression(C=0.5, max_iter=3000).fit(augmented, train_bits[:, j])
        for i, outcome in enumerate(PATTERNS):
            prefix = np.tile(outcome[:j], (len(test_x), 1))
            p = fit.predict_proba(np.column_stack([test_x, prefix]))
            joint[:, i] *= p[:, outcome[j]]
    return joint


def refit_behavior_baselines(frame, folds):
    x = behavior_design(frame)
    bits = frame[[b + "YesNo" for b in BEHAVIORS]].to_numpy()
    observed = bits @ np.array([4, 2, 1])
    chain = np.ones((len(x), 8))
    empirical = np.empty_like(chain)
    assert pd.DataFrame({"fold": folds, "pair": frame.expID}).groupby("pair").fold.nunique().max() == 1
    for fold in np.unique(folds):
        test = folds == fold
        chain[test] = chain_prediction(x[~test], bits[~test], x[test])
        for label in frame.CallType.unique():
            inside = frame.CallType.eq(label).to_numpy()
            counts = np.bincount(observed[~test & inside], minlength=8) + 0.5
            empirical[test & inside] = counts / counts.sum()
    np.testing.assert_allclose(chain.sum(axis=1), 1)
    return observed, {"岭链": chain, "经验基线": empirical}


def compare_playback(archive):
    frame = local("data/Data02*.csv")
    flags = frame[[b + "YesNo" for b in BEHAVIORS]].to_numpy(dtype=bool)
    times = frame[[b + "Latency" for b in BEHAVIORS]].to_numpy()
    multiple = [row[flag] for row, flag in zip(times, flags) if flag.sum() >= 2]
    assert all(np.isfinite(row).all() for row in multiple)
    print("多行为试验及其中首发时间不全相同的试验", len(multiple), sum(np.ptp(row) > 0 for row in multiple))
    held = local("问题3*/cv.csv")
    saved = external(archive, "q3_cv_combo_predictions").query("model == 'ridge_chain'")
    saved = saved.set_index("row_id").loc[frame.index]
    np.testing.assert_array_equal(frame.expID, saved.exp_id)
    cols = ["p_" + "".join(map(str, pattern)) for pattern in PATTERNS]
    _, date_fit = refit_behavior_baselines(frame, saved.fold.to_numpy())
    np.testing.assert_allclose(date_fit["岭链"], saved[cols].to_numpy(), atol=1e-8)
    own_fold = held.query("model == 'main'").set_index("row").loc[frame.index]
    np.testing.assert_array_equal(frame.expID, own_fold.expID)
    observed, pair_fit = refit_behavior_baselines(frame, own_fold.fold.to_numpy())
    rows = [[model, sub.logloss.mean(), sub.brier_any.mean()] for model, sub in held.groupby("model")]
    for name, probs in pair_fit.items():
        brier = np.mean((1 - probs[:, 0] - (observed > 0))**2)
        rows.append([name, log_loss(observed, probs, labels=np.arange(8)), brier])
    print(pd.DataFrame(rows, columns=["模型", "联合LogLoss", "任一反应Brier"]))
    latency = local("问题3*/time_cv.csv")
    rows = []
    for behavior, sub in latency.groupby("behavior"):
        recorded = frame[behavior + "YesNo"].eq(1)
        t = frame[behavior + "Latency"]
        errors = []
        for fold, test_rows in sub.groupby("fold"):
            test = own_fold.fold.eq(fold)
            train_times = t[~test & recorded]
            test_times = t[test & recorded].to_numpy()
            np.testing.assert_allclose(test_times, test_rows.observed)
            errors.extend(zip(abs(test_times - test_rows["median"]), abs(test_times - train_times.mean()),
                              abs(test_times - train_times.median())))
        rows.append([behavior, len(errors), *np.mean(errors, axis=0)])
    print(pd.DataFrame(rows, columns=["事件", "n", "Stan中位数_MAE秒", "训练均值_MAE秒", "训练中位数_MAE秒"]))


def compare_radius(archive):
    frame = local("data/Data02*.csv")
    contexts = ["after", "commuting", "searching"]
    labels = ["control", *CALLS]
    distances = np.linspace(5, 200, 1951)
    grid = pd.DataFrame(product(labels, distances, [8], contexts),
                        columns=["CallType", "Distance", "Npenguins", "Context"])
    bits = frame[[b + "YesNo" for b in BEHAVIORS]].to_numpy()
    prob = chain_prediction(behavior_design(frame), bits, behavior_design(grid))
    prob = prob.reshape(len(labels), len(distances), len(contexts), 8)
    fraction = frame.loc[frame.Type.eq("call"), "Context"].value_counts(normalize=True)
    weights = {"情境混合": fraction.loc[contexts].to_numpy(), "通行": np.array([0, 1, 0])}
    channel = local("问题2*/propagation_cells.csv")
    reference = external(archive, "q4_scenario_summary").set_index(["call_type", "scenario"])
    value = PATTERNS @ np.array([0.2, 0.35, 0.45])
    scenarios = [("reference", .5, 0), ("threshold_060", .6, 0),
                 ("threshold_070", .7, 0), ("fidelity_loss_20", .5, .2)]
    results = []
    for i, (label, display) in enumerate(zip(CALLS, ["Flat", "Modulated", "Two-voice"]), start=1):
        curves = []
        for _, rows in channel[channel.call == display].groupby("dimension"):
            model = IsotonicRegression(increasing=False, out_of_bounds="clip")
            model.fit(np.log2(rows.distance_m), rows["mean"], sample_weight=rows.valid)
            curves.append(model.predict(np.log2(distances)))
        fidelity = np.mean(curves, axis=0)
        for case, weight in weights.items():
            marginal = np.einsum("sdcb,c->sdb", prob, weight)
            for name, threshold, loss in scenarios:
                adjusted = (1 - loss) * fidelity
                retention = np.minimum(1, expit((adjusted - threshold) / .06) /
                                       expit((fidelity - .5) / .06))
                treatment = marginal[0] + retention[:, None] * (marginal[i] - marginal[0])
                score = adjusted * np.maximum(0, (treatment - marginal[0]) @ value)
                failed = np.flatnonzero((adjusted < threshold) | (score < .08))
                radius = distances[-1] if not failed.size else (distances[failed[0]-1] if failed[0] else np.nan)
                p100 = 1 - treatment[np.abs(distances - 100).argmin(), 0]
                if case == "情境混合":
                    row = reference.loc[(label, name)]
                    np.testing.assert_allclose([radius, p100], [row.radius_m, row.p_any_100m], atol=1e-8)
                results.append([case, label, name, radius, p100])
    print(pd.DataFrame(results, columns=["情境", "声型", "情景", "半径_米", "100米任一响应"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("support_zip", type=Path, help="C_support_74项校验代码与图表.zip")
    args = parser.parse_args()
    with ZipFile(args.support_zip) as archive:
        check_inputs(archive)
        compare_calls(archive)
        compare_distances(archive)
        compare_playback(archive)
        compare_radius(archive)
