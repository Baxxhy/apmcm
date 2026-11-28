"""Build in a process-isolated directory and atomically publish a reusable binary."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import sys
from cmdstanpy import CmdStanModel, cmdstan_path


def compiled(stan_file):
    stan_file=Path(stan_file)
    config=(sys.platform+cmdstan_path()+os.environ.get("CXX","")).encode()
    cache_hash=hashlib.sha256(stan_file.read_bytes()+config).hexdigest()[:18]
    cache=Path(tempfile.gettempdir())/f"apmcm-q2-stan-{os.getuid()}"/cache_hash
    cache.mkdir(parents=True,exist_ok=True)
    exe=cache/stan_file.stem
    if not exe.exists():
        with tempfile.TemporaryDirectory(dir=cache) as work:
            source=Path(work)/stan_file.name
            shutil.copyfile(stan_file,source)
            model=CmdStanModel(stan_file=str(source))
            os.replace(model.exe_file,exe)
    return CmdStanModel(exe_file=str(exe))
