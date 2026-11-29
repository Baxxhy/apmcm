"""Rebuild the current fusion results, independent checks, manuscript and figures."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REL=HERE/"fusion_release"


def execute(script,*options):
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",MPLBACKEND="Agg")
    print(script.name, *options, flush=True)
    subprocess.run([sys.executable,"-B",str(script),*options], check=True, env=env)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true",help="Fit the new acoustic classifier, held-distance Weibulls and hierarchical joint models afresh.")
    parser.add_argument("--pdf",action="store_true",help="Also render the English draft locally using Pandoc and Chromium.")
    parser.add_argument("--legacy",action="store_true",help="Run the earlier Hill–Ising analysis.")
    args=parser.parse_args()
    if args.legacy:
        opts=["--refit"] if args.refit else []
        execute(HERE/"reproduce_legacy.py",*opts)
        return
    execute(REL/"q12/permutations.py")
    if args.refit:
        execute(REL/"q12/classification.py")
        execute(REL/"q12/weibull_folds.py")
        execute(REL/"q3/fit_joint.py","--force")
    execute(REL/"q12/propagation.py")
    execute(REL/"q3/evaluate.py")
    execute(REL/"q4/run.py")
    execute(REL/"q12/figures.py")
    execute(REL/"q12/call_figure.py")
    execute(REL/"fusion_verify.py")
    execute(REL/"manuscript.py")
    if args.pdf:
        execute(HERE/"render_paper.py")


if __name__=="__main__":
    main()
