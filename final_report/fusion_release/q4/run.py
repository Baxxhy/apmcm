"""Run all Q4 analyses, or rebuild tables and the paper figure from retained draws."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import DEFAULT_RESULTS, ROOT, generate
from summaries import representative, radius_summary


def saved(results):
    policies=pd.read_csv(results/"q4_policy.csv").set_index("policy_id")
    with np.load(results/"q4_draw_sources.npz") as f:
        sources=dict(f)
    with np.load(results/"q4_draw_predictions.npz") as f:
        obs,pop,fid=f["paired"],f["population"],f["fidelity"]
    with np.load(results/"q4_radius_draws.npz") as f:
        first,reasons=f["first_failure"],f["failure_reason"]
    raw=pd.read_csv(next((ROOT/"data").glob("Data02*")))
    return policies,sources,obs,pop,fid,first,reasons,raw


def run(args):
    path=args.results
    if args.saved:
        values=saved(path)
    else:
        values=generate(path,args.draws,args.seed,args.batch)
    policies,sources,obs,pop,fid,first,why,raw=values
    support=representative(path,policies,sources,obs,pop,fid,raw)
    radius_summary(path,policies,first,why,sources["distance_m"],support)
    hashes={}
    for name in ("q2_fusion_inputs.npz","q3_chain_full.npz","q4_draw_sources.npz",
                 "q4_draw_predictions.npz","q4_radius_draws.npz","q4_policy.csv"):
        with (path/name).open("rb") as f:
            hashes[name]=hashlib.file_digest(f,"sha256").hexdigest()
    info={"seed":int(sources.get("seed",args.seed)),"n_draws":len(obs),"n_policies":len(policies),
        "n_grid":len(sources["distance_m"]),"domain_m":[5,200],"grid_step_m":.1,
        "population_quadrature":"15-point Gauss-Hermite for each marginal outcome probability",
        "context_order":["commuting","searching","after","standardized"],"context_counts":sources["context_counts"].tolist(),
        "interval_type":{"isotonic_blocks":"assumed-template-block sensitivity plus new-group and new-track posterior prediction",
              "weibull_posterior":"model-conditional posterior prediction for a paired new group and new tracks"},
        "failure_index":"0 gives an empty set; 1..1950 indicates first failed grid point; 1951 is right censored",
        "failure_reason":"0 right censored; 1 fidelity below threshold; 2 ACE below floor; 3 both",
        "treatment_contrast":"same posterior draw and latent group across every stimulus; independent natural tracks by call",
        "radius_quantiles":"empirical inverse CDF including the empty-set mass coded 0 m and censored capability coded 200 m",
        "source_sha256":hashes}
    (path/"q4_metadata.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    from figure import render
    render(path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=DEFAULT_RESULTS)
    p.add_argument("--draws",type=int,default=1600)
    p.add_argument("--seed",type=int,default=20261129)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--saved",action="store_true")
    run(p.parse_args())
