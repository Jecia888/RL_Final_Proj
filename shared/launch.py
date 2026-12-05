"""Locate the inference interpreter for command-line entry points."""

import importlib.util
import os
from pathlib import Path
import sys

from shared.act_deployment import policy_python


def ensure_torch():
    if importlib.util.find_spec("torch") is None:
        interpreter = policy_python(None)
        print(f"PyTorch is unavailable in {sys.executable}. Using {interpreter}.", flush=True)
        script = str(Path(sys.argv[0]).resolve())
        os.execv(str(interpreter), [str(interpreter), script, *sys.argv[1:]])
