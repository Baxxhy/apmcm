"""Run the four-question analysis sequentially on CPU. Reuse supplied posterior draws by default."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
Q1=next(ROOT.glob("问题1*/gated_pipeline.py")).parent
Q2=next(ROOT.glob("问题2*/hill_fit.py")).parent
Q3=next(ROOT.glob("问题3*/ising_predict.py")).parent
Q4=next(ROOT.glob("问题4*/ace.py")).parent
VAL=ROOT/"validation"
PAPER=ROOT/"final_report"


def run(folder,script,*args):
    env=os.environ.copy()
    for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]:
        env[k]="1"
    env["PYTHONDONTWRITEBYTECODE"]="1"
    print(f"[{folder.name}] {script} {' '.join(args)}",flush=True)
    subprocess.run([sys.executable,"-B",script,*args],check=True,cwd=folder,env=env)


def main(refit):
    if refit:
        run(Q1,"gated_pipeline.py")
        run(Q2,"fit.py","--upgrade")
        for model in ["ising","mixed_response","paired","cure_aft","hurdle","hurdle_poisson"]:
            run(Q3,"fit.py",model)
        for model in ["ising","chain","mixed_response","cure_aft","hurdle","hurdle_poisson"]:
            for fold in range(5):
                options=["--sampling","2500"] if model=="chain" and fold==0 else []
                run(Q3,"fit.py",model,"--fold",str(fold),*options)
        for script in ["paired.py","behavior_results.py","intensity_survival.py","date_validation.py","publish_results.py"]:
            run(Q3,script)
    for directory,script in [(Q1,"check_gates.py"),(Q2,"verify_upgrade.py"),(Q3,"verify_behavior.py"),
                             (Q4,"ace.py"),(Q4,"uncertain_call.py"),(Q4,"sensitivity.py"),(Q4,"ace_bootstrap.py"),
                             (Q4,"decision_figures.py"),(VAL,"cross_validation.py"),(VAL,"posterior_checks.py"),
                             (VAL,"independent_verify.py"),(PAPER,"evidence_figure.py")]:
        run(directory,script)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    main(parser.parse_args().refit)
