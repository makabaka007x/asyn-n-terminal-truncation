"""Resolve dataset paths independently of the analysis output directory."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
default = HERE.parent / "mdtraj"
if not default.exists() and HERE.parent.name == "code":
    default = HERE.parents[1] / "mdtraj"
DATA = Path(os.environ.get("ASYN_DATA", default)).expanduser().resolve()
OUTPUT = Path(os.environ.get("ASYN_OUTPUT", HERE / "outputs")).expanduser().resolve()
NAMES = ("1-140", "7-140", "41-140")
if DATA == OUTPUT or DATA in OUTPUT.parents:
    raise ValueError("Choose an output directory outside the dataset.")
