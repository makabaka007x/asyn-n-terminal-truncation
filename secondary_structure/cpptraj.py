"""Regenerate LCPO and secondary-structure inputs in a scratch directory."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from settings import DATA, NAMES, OUTPUT

for key in NAMES:
    path = DATA / "aa" / key
    dest = OUTPUT / "cpptraj" / key
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        for filename in ["trajectory.xtc", "topology.pdb"]:
            shutil.copyfile(path / filename, Path(tmp) / filename)
        subprocess.run(
            ["cpptraj", "-i", str(Path(__file__).with_name(key + ".in").resolve())],
            cwd=tmp,
            check=True,
        )
        for f in Path(tmp).glob("*.dat"):
            shutil.copyfile(f, dest / f.name)
