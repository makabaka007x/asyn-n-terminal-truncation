from settings import DATA, OUTPUT

"""LCPO contributions on whole, capped chains. CPPTRAJ numbers ACE as 1."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from aa01_system_setup.constructs import FIRST, LAST, NFRAMES

out = OUTPUT / "surface_area"
out.mkdir(exist_ok=True, parents=True)
root = DATA
aa = OUTPUT / "basic/data"
for ent in json.loads((aa / "source_manifest.json").read_text()):
    k = ent["system"]
    if len(sys.argv) > 1 and sys.argv[1] != k:
        continue
    src = ent["paths"]
    start = ent["biological_residue_start"]
    with tempfile.TemporaryDirectory() as tmp:
        code = f"parm {root / src['pdb']}\ntrajin {root / src['xtc']} {FIRST + 1} {LAST + 1}\n"
        code += (
            "".join(
                f"surf R{i} :{i - start + 2} out residue.dat\n"
                for i in range(start, 141)
            )
            + "run\nquit\n"
        )
        res = subprocess.run(
            ["cpptraj"],
            input=code,
            cwd=tmp,
            text=True,
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if res.returncode:
            print(res.stdout[-1500:])
            res.check_returncode()
        table = np.loadtxt(Path(tmp) / "residue.dat")[:, 1:]
        assert table.shape == (NFRAMES, 141 - start)
        y = pd.read_csv(aa / f"core/{k}_per_frame_0-400ns.csv").sasa_nac_A2.to_numpy()[
            FIRST:
        ]
        err = np.abs(table[:, 61 - start : 96 - start].sum(axis=1) - y)
        print(k, err.mean(), err.max(), table.mean(axis=0).min(), flush=True)
        assert err.max() < 0.02
        pd.DataFrame(
            dict(residue=np.arange(start, 141), lcpo_A2=table.mean(axis=0))
        ).to_csv(out / f"{k}_lcpo.csv", index=False)
