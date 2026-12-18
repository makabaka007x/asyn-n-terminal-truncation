import json
import subprocess

import numpy as np

from aa01_system_setup.constructs import FIRST, LAST, NFRAMES
from settings import DATA, OUTPUT

T = OUTPUT / "surface_area"
T.mkdir(exist_ok=True, parents=True)
base = OUTPUT / "basic/data"
p = json.loads((base / "source_manifest.json").read_text())[0]["paths"]
for k in [0, 7, 41]:
    code = f"parm {(DATA / p['pdb']).resolve()}\ntrajin {(DATA / p['xtc']).resolve()} {FIRST + 1} {LAST + 1}\n"
    if k:
        code += f"strip :1-{k}\n"
    code += f"surf nac :{62 - k}-{96 - k} out v{k}.dat\nrun\nquit\n"
    res = subprocess.run(
        ["cpptraj"],
        input=code,
        cwd=T,
        text=True,
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (T / f"v{k}.log").write_text(res.stdout)
    res.check_returncode()
    arr = np.loadtxt(T / f"v{k}.dat")[:, 1]
    assert len(arr) == NFRAMES
    ref = np.loadtxt(T / "v0.dat")[:, 1]
    print(
        k,
        arr.mean(),
        np.percentile(arr - ref, [0, 25, 50, 75, 100]),
        np.mean(arr < ref - 0.01),
        flush=True,
    )
