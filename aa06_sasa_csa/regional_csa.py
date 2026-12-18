import ctypes as ct
import json
from pathlib import Path

import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import XTCFile

from aa01_system_setup.constructs import DT_PS, FIRST, LAST
from settings import DATA, OUTPUT

T = OUTPUT / "surface_area"
T.mkdir(exist_ok=True, parents=True)
calc = ct.CDLL(str(Path(__file__).with_name("area.so"))).calc
calc.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
calc.restype = None
for e in json.loads((OUTPUT / "basic/data/source_manifest.json").read_text()):
    k = e["system"]
    p = e["paths"]
    start = e["biological_residue_start"]
    atoms = [
        r
        for r in (DATA / p["pdb"]).read_text().splitlines()
        if r.startswith(("ATOM  ", "HETATM"))
    ]
    ix = [
        q
        for q, r in enumerate(atoms)
        if start <= int(r[22:26]) <= 140 and r[12:16].strip().lstrip("123")[0] != "H"
    ]
    res = np.array([int(atoms[q][22:26]) for q in ix])
    ca = [q for q, r in enumerate(atoms) if r[12:16].strip() == "CA"]
    assert [int(atoms[q][22:26]) for q in ca] == list(range(start, 141))
    group = np.searchsorted([6, 40, 60, 95, 140], res).astype("i")
    r = np.array(
        [
            0.14 + dict(C=0.17, O=0.152, N=0.155, S=0.18)[atoms[q][12:16].strip()[0]]
            for q in ix
        ]
    )
    rr = []
    areas = []
    with XTCFile(str(DATA / p["xtc"])) as f:
        f.seek(FIRST)
        for begin in range(FIRST, LAST + 1, 250):
            xx = []
            for t in range(begin, min(LAST + 1, begin + 250)):
                fr = f.read()
                assert abs(fr.time - t * DT_PS) < 0.1
                z = fr.x[ca].astype(float)
                assert np.linalg.norm(np.diff(z, axis=0), axis=1).max() < 0.5
                rr.append(np.linalg.norm(z - z.mean(0), axis=1))
                xx.append(fr.x[ix])
            x = np.array(xx, dtype="d", order="C")
            a = np.zeros((len(xx), 28))
            calc(
                len(xx),
                len(ix),
                480,
                x.ctypes.data,
                r.ctypes.data,
                group.ctypes.data,
                a.ctypes.data,
            )
            areas.append(a)
    a = np.vstack(areas)
    m = a[:, :25].reshape(-1, 5, 5)
    surface = a[:, 25:]
    assert np.all(np.diff(surface, axis=1) >= -1.0e-8)
    np.savez(T / (k + ".npz"), r=rr, csa=m, area=surface)
    print(k, surface.mean(0), flush=True)
    for i, j in zip(*np.triu_indices(5, k=1)):
        b = m[:, i, j]
        if b.max() > 0:
            print(
                i,
                j,
                np.round(
                    [b.mean(), np.mean(b == 0), *np.percentile(b, [50, 95, 100])], 3
                ),
                flush=True,
            )
