"""Run all unique date holdouts with four CPU chains, preserving training track effects."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from paired_chain import FEATURES, PREVIOUS, RESULTS, fit_data, read_frames, split_key
from fit import compiled


def sample(model, frame, key, full, settings):
    stan_name = "response" if model == "chain" else "ising"
    folder = RESULTS / "q3_posteriors"
    folder.mkdir(parents=True, exist_ok=True)
    name = model + "_" + key
    output = RESULTS / "q3_chain_full.npz" if full else folder / (name + ".npz")
    diag = folder / (name + ".json")
    data, groups, tracks = fit_data(frame, model)
    data_hash = hashlib.sha256(json.dumps(data, sort_keys=True, default=lambda v: np.asarray(v).tolist()).encode()).hexdigest()
    source_hash = hashlib.sha256((PREVIOUS / (stan_name + ".stan")).read_bytes()).hexdigest()
    seed = (52106 + int(key[:6],16) + (100 if model == "ising" else 0))
    if not settings.force and output.exists() and diag.exists():
        record = json.loads(diag.read_text())
        if record["data_sha256"] == data_hash and record["source_sha256"] == source_hash and record["seed"] == seed and record["warmup"] == settings.warmup and record["samples_per_chain"] >= settings.samples:
            return record
    iterations = settings.samples
    with tempfile.TemporaryDirectory() as tmp:
        for attempt in range(3):
            fit = compiled(model).sample(data=data, chains=4, parallel_chains=4, iter_warmup=settings.warmup,
                       iter_sampling=iterations, seed=seed, adapt_delta=.95, inits=0, max_treedepth=12,
                       show_progress=False, show_console=False, output_dir=tmp)
            summary = fit.summary()
            diagnostics = fit.method_variables()
            record = dict(model=model, train_key=key, subset="full" if full else "date_holdout", n_train=len(frame),
                          seed=seed, chains=4, warmup=settings.warmup, samples_per_chain=iterations,
                          rhat_max=float(summary.R_hat.max()), bulk_ess_min=float(summary.ESS_bulk.min()),
                          tail_ess_min=float(summary.ESS_tail.min()), divergences=int(diagnostics["divergent__"].sum()),
                          depth_limit=int((diagnostics["treedepth__"]>=12).sum()), source_sha256=source_hash,
                          data_sha256=data_hash, posterior_file=str(output.relative_to(RESULTS)))
            if record["rhat_max"] <= 1.01 and record["divergences"] == 0 and record["bulk_ess_min"] >= 100:
                break
            iterations *= 2
        else:
            raise RuntimeError(f"Diagnostic threshold not reached: {record}")
        # Use one thousand evenly represented CV draws; save every full-model draw for Q4.
        within = np.arange(record["samples_per_chain"]) if full else np.linspace(0,record["samples_per_chain"]-1,250,dtype=int)
        index = np.concatenate([c*record["samples_per_chain"] + within for c in range(4)])
        names = ({"b":"b","sg":"sg","st":"st","track_z":"v","group_z":"u"} if model=="chain" else
                 {"beta":"beta","sg":"group_sd","st":"track_sd","track_z":"track_z","group_z":"group_z"})
        values = {k:fit.stan_variable(v)[index] for k,v in names.items() if full or k!="group_z"}
        values.update(groups=groups, tracks=tracks, features=FEATURES if model=="chain" else __import__("ising_predict").FEATURES,
                      chain_id=index//record["samples_per_chain"]+1,sample_id=index%record["samples_per_chain"]+1,
                      training_row=np.array(frame.index,int), data_sha256=data_hash)
        temp = output.with_name(output.stem+".building.npz")
        np.savez_compressed(temp, **values)
        os.replace(temp, output)
        diag.write_text(json.dumps(record, indent=2))
        print(f"Saved {name} ({len(frame)} rows) Rhat={record['rhat_max']:.4f}",flush=True)
        return record


def main(args):
    frame, folds = read_frames()
    RESULTS.mkdir(exist_ok=True, parents=True)
    folds.to_csv(RESULTS/"q3_folds.csv",index=False)
    full = sample("chain",frame,split_key(frame.index),True,args)
    if args.full_only:
        return
    records = {(full["model"],full["train_key"]):full}
    for scheme in ["published","regenerated"]:
        for fold in range(1,6):
            train = frame[folds[scheme].ne(fold)]
            for model in ["chain","ising"]:
                key = split_key(train.index)
                if (model,key) not in records:
                    records[model,key]=sample(model,train,key,False,args)
    pd.DataFrame(records.values()).to_csv(RESULTS/"q3_diagnostics.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup",type=int,default=1000)
    parser.add_argument("--samples",type=int,default=1000)
    parser.add_argument("--full-only",action="store_true")
    parser.add_argument("--force",action="store_true",help="Refit even when a verified cache matches the training rows.")
    main(parser.parse_args())
