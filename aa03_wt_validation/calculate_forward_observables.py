"""All-frame, local SPARTA+ and fixed-solvent Pepsi-SAXS forward calculations."""

import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import MDAnalysis as mda
import numpy as np

from aa01_system_setup.constructs import DT
from settings import DATA, OUTPUT

BASE = OUTPUT / "experimental_validation"
PROJECT = DATA
PHYS = PROJECT / "aa/1-140"
OUT = BASE / "data/calculated"
TMP = OUT / "work"
TMP.mkdir(parents=True, exist_ok=True)
SPARTA = Path(os.environ["SPARTA_DIR"])
PEPSI = os.environ.get("PEPSI_SAXS", "Pepsi-SAXS")
ATOMS = ["N", "CA", "CB", "C", "HN", "HA"]
start = time.time()
u = mda.Universe(
    str(PHYS / "topology.pdb"),
    str(PHYS / "trajectory.xtc"),
)
# Retain every trajectory frame in the prespecified window; add no statistical reweighting.
ix = np.flatnonzero(
    (np.arange(len(u.trajectory)) * DT >= 100)
    & (np.arange(len(u.trajectory)) * DT <= 400)
)
atoms = u.select_atoms("resid 1:140")
template = []
for i, a in enumerate(atoms):
    name = a.name
    rn = "HIS" if a.resname in ["HIP", "HIE", "HID"] else a.resname
    template.append(
        (i + 1, name, rn, int(a.resid), ("H" if name.startswith("H") else name[0]))
    )
manifest = []
for frame in ix:
    u.trajectory[frame]
    path = TMP / f"frame_{frame:05d}.pdb"
    if not path.exists():
        with path.open("w") as f:
            for (serial, name, rn, resid, element), (x, y, z) in zip(
                template, atoms.positions
            ):
                f.write(
                    f"ATOM  {serial:5d} {name:^4s} {rn:3s} A{resid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}\n"
                )
            f.write("TER\nEND\n")
    manifest.append(dict(frame=int(frame), time_ns=float(frame * DT), pdb=str(path)))
print("PDBs prepared", len(ix), "elapsed_s", round(time.time() - start, 1), flush=True)
(BASE / "data/calculated/frame_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)


def predict_chunk(frames):
    dest = OUT / "forward_chunks" / f"chunk_{frames[0]:05d}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return len(frames), "cached"
    work = TMP / f"run_{frames[0]:05d}"
    work.mkdir(exist_ok=True)
    paths = [TMP / f"frame_{f:05d}.pdb" for f in frames]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    r = subprocess.run(
        [
            str(SPARTA / "bin/SPARTA+.static.linux9"),
            "-in",
            *[str(p) for p in paths],
            "-spartaDir",
            str(SPARTA),
        ],
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    (work / "sparta.log").write_text(r.stdout)
    shifts = np.full((len(frames), 140, 6), np.nan, dtype=np.float32)
    secondary = np.copy(shifts)
    sigmas = np.copy(shifts)
    curves = []
    for k, (frame, p) in enumerate(zip(frames, paths)):
        pred = work / f"{p.stem}_pred.tab"
        if not pred.exists():
            pred = work / "pred.tab"
        if not pred.exists():
            raise RuntimeError(
                "Missing SPARTA output " + str(pred) + " " + r.stdout[-500:]
            )
        for line in pred.read_text().splitlines():
            fields = line.split()
            if len(fields) != 9 or not fields[0].isdigit():
                continue
            resid = int(fields[0])
            atom = fields[2]
            if atom in ATOMS and 1 <= resid <= 140:
                j = ATOMS.index(atom)
                shifts[k, resid - 1, j] = float(fields[4])
                secondary[k, resid - 1, j] = float(fields[3])
                sigmas[k, resid - 1, j] = float(fields[8])
        saxs = work / f"{p.stem}_saxs.dat"
        rr = subprocess.run(
            [PEPSI, str(p), "-o", str(saxs), "-ms", ".3", "-ns", "151", "--dro", "5"],
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if not saxs.exists():
            raise RuntimeError("Missing SAXS output " + rr.stdout[-500:])
        profile = np.loadtxt(saxs)
        curves.append(profile[:, 1])
        q = profile[:, 0]
    if np.isnan(shifts[:, :, 0]).all():
        raise ValueError("No nitrogen predictions")
    np.savez_compressed(
        dest,
        frames=np.asarray(frames),
        time_ns=np.asarray(frames) * DT,
        atoms=ATOMS,
        shifts=shifts,
        secondary_shifts=secondary,
        predictor_sigma=sigmas,
        q_A_inv=q,
        saxs=np.asarray(curves),
    )
    shutil.rmtree(work)
    return len(frames), "computed"


chunks = [ix[k : k + 50].tolist() for k in range(0, len(ix), 50)]
done = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for n, status in ex.map(predict_chunk, chunks):
        done += n
        if done % 250 == 0 or done == len(ix):
            print(
                "Forward frames",
                done,
                "/",
                len(ix),
                "elapsed_s",
                round(time.time() - start, 1),
                status,
                flush=True,
            )
parts = [np.load(OUT / "forward_chunks" / f"chunk_{c[0]:05d}.npz") for c in chunks]
np.savez_compressed(
    OUT / "WT_forward_observables_100-400ns.npz",
    **{
        key: np.concatenate([r[key] for r in parts], axis=0)
        for key in [
            "frames",
            "time_ns",
            "shifts",
            "secondary_shifts",
            "predictor_sigma",
            "saxs",
        ]
    },
    atoms=ATOMS,
    q_A_inv=parts[0]["q_A_inv"],
)
print("COMPLETE", len(ix), "frames; seconds", round(time.time() - start, 1), flush=True)
