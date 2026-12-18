"""Residue charge classes and normalized Kyte–Doolittle hydropathy."""

import pandas as pd

from cg08_model_assembly.trajectory import chain
from settings import OUTPUT

root = OUTPUT / "sequence_properties"
root.mkdir(exist_ok=True, parents=True)
values = dict(
    zip(
        "ILE VAL LEU PHE CYS MET ALA GLY THR SER TRP TYR PRO HIS GLU GLN ASP ASN LYS ARG".split(),
        [
            4.5,
            4.2,
            3.8,
            2.8,
            2.5,
            1.9,
            1.8,
            -0.4,
            -0.7,
            -0.8,
            -0.9,
            -1.3,
            -1.6,
            -3.2,
            -3.5,
            -3.5,
            -3.5,
            -3.5,
            -3.9,
            -4.5,
        ],
    )
)
for k in ("1-140", "7-140", "41-140"):
    a, _ = chain(k)
    df = pd.DataFrame(
        {
            "charge": [
                dict(LYS=1, ARG=1, ASP=-1, GLU=-1).get(x, 0) for x in a["names"]
            ],
            "hydropathy": [(values[x] + 4.5) / 9 for x in a["names"]],
        },
        index=range(a["first"], 141),
    )
    print(k, df.sum().to_dict())
    df.to_csv(root / f"{k}_sequence.csv", index_label="residue")
