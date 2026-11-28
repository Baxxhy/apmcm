"""Run the complete upgraded first question from any working directory."""
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
steps=["permanova.py","two_stage.py","gated_bayes.py","gate_validation.py","gate_figures.py","check_gates.py"]
if __name__=="__main__":
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    for step in steps:
        subprocess.run([sys.executable,"-B",str(ROOT/step)],cwd=ROOT,env=env,check=True)
    print(f"Outputs in {ROOT/'results'}")
