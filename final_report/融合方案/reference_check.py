"""Rebuild the reviewed reference analysis and measure the effect of freezing its date folds."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd

SOURCE_HASHES = {
    "run_c.py": "5691a66dfff246fb9c54fa4ea6b38992582a4b6f9c36ace1b8b7dd9e3a8f9fb3",
    "acoustics.py": "f70b7f5f3c9dc7a2d50abdbfdc48dd9c6a20509af507fbd7090ee4a1a0953b1f",
    "playback.py": "133d968e528a8f74dced3b23573d56aa4e1560cdc343e68cc743a76c57b7aee0",
    "verify_c.py": "0f5f15997cd6358cb4ae75635ef3ef5bc074202d341b31547c5832381e1a03cd",
}


def date_table(predictions):
    rows = predictions.loc[predictions.model == "ridge_chain"]
    assert rows.groupby("date").fold.nunique().eq(1).all()
    return rows.groupby("date").agg(fold=("fold", "first"), pairs=("exp_id", "nunique"))


def audit(data, archive, output, scratch):
    data_zip = scratch / "verified_csv_members.zip"
    with ZipFile(archive) as inputs, ZipFile(data_zip, "w") as repacked:
        meta = json.loads(inputs.read("run_metadata.json"))
        for name, expected in SOURCE_HASHES.items():
            content = inputs.read(name)
            assert hashlib.sha256(content).hexdigest() == expected
            (scratch / name).write_bytes(content)
        for item in meta["source_members"].values():
            name = item["member"]
            content = (data / Path(name).name).read_bytes()
            assert hashlib.sha256(content).hexdigest() == item["sha256"]
            repacked.writestr(ZipInfo(name), content)
        with inputs.open("results/q3_cv_combo_predictions.csv") as f:
            published = date_table(pd.read_csv(f))
        with inputs.open("results/q3_cv_metrics.csv") as f:
            published_metrics = pd.read_csv(f)
    env = {**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(scratch / "mpl")}
    for command in [["run_c.py", "--zip", str(data_zip)], ["verify_c.py"]]:
        subprocess.run([sys.executable, "-B", *command], cwd=scratch, env=env, check=True)
    scores = "q3_cv_metrics.csv"
    original_run = scratch / "results"
    local_dates = date_table(pd.read_csv(original_run / "q3_cv_combo_predictions.csv"))
    dates = published.rename(columns={"fold": "published_fold"}).join(local_dates.fold.rename("regenerated_fold"))
    assert dates.notna().all().all() and dates.pairs.sum() == 139
    dates.to_csv(output / "date_folds.csv")
    sys.path.insert(0, str(scratch))
    import playback

    class FrozenDateFolds:
        def __init__(self, n_splits):
            self.n_splits = n_splits

        def split(self, x, groups):
            fold = groups.map(published.fold)
            assert fold.notna().all() and fold.nunique() == self.n_splits
            for index in sorted(fold.unique()):
                yield np.flatnonzero(fold != index), np.flatnonzero(fold == index)

    frozen = scratch / "frozen"
    frozen.mkdir()
    with patch.object(playback, "GroupKFold", FrozenDateFolds):
        playback.report_playback(pd.read_csv(next(data.glob("Data02_*.csv"))), frozen, frozen, meta["seed"] + 2)
    fixed_metrics = pd.read_csv(frozen / scores)
    keys = ["target", "model"]
    a = published_metrics.set_index(keys).sort_index()
    b = fixed_metrics.set_index(keys).sort_index()
    assert a.index.equals(b.index) and np.allclose(a, b, equal_nan=True, atol=1e-7, rtol=0)
    combined = pd.concat([frame.assign(source=name) for name, frame in [
        ("archived", published_metrics), ("locked_refit", fixed_metrics),
        ("regenerated_refit", pd.read_csv(original_run / scores))]])
    combined.to_csv(output / "reference_cv_recheck.csv", index=False)
    current_meta = json.loads((scratch / "run_metadata.json").read_text())
    checks = json.loads((original_run / "verification.json").read_text())
    assert checks["status"] == "PASS" and checks["checks"] == 74
    record = dict(verified_csv_members=len(meta["source_members"]), reviewed_code_sha256=SOURCE_HASHES,
                  archived_full_zip_sha256_claim=meta["input_zip_sha256"],
                  reconstructed_csv_container_sha256=current_meta["input_zip_sha256"],
                  archived_runtime=meta["runtime"], local_runtime=current_meta["runtime"],
                  locked_cv_metric_max_error=float(np.nanmax(np.abs(a-b))), reconstructed_run_checks=checks)
    (output / "reference_recheck.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        audit(args.data.resolve(), args.archive.resolve(), args.output.resolve(), Path(temp))
