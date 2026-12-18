"""Shared atomistic data definitions and two supported sampling intervals."""

import os

import numpy as np

from settings import DATA as ROOT
from settings import NAMES, OUTPUT

OUT = OUTPUT / "basic"
SYSTEMS = [dict(key=k, start=int(k.split("-")[0])) for k in NAMES]
DT_PS = int(os.environ.get("ASYN_AA_PS", "1000"))
if DT_PS not in (40, 1000):
    raise ValueError("Use 1000 for the archive or 40 for the original AA data")
DT = DT_PS / 1000
FIRST = 100000 // DT_PS
LAST = 400000 // DT_PS
NFRAMES = LAST - FIRST + 1
TIME = np.arange(LAST + 1, dtype=float) * DT
WINDOWS = {
    "0-400ns": (TIME >= 0) & (TIME <= 400),
    "100-400ns": (TIME >= 100) & (TIME <= 400),
    "100-250ns": (TIME >= 100) & (TIME < 250),
    "250-400ns": (TIME >= 250) & (TIME <= 400),
}
STATE_CODES = {
    "beta": ("E", "B"),
    "helix": ("G", "H", "I"),
    "coil": ("0", "C"),
    "turn": ("T",),
    "bend": ("S",),
}
METRICS = {
    "rmsd_A": ("Cα RMSD (Å)", "Å"),
    "rg_whole_A": ("Whole-chain Rg (Å)", "Å"),
    "rg_common_A": ("Rg, residues 41–140 (Å)", "Å"),
    "sasa_whole_A2": ("Whole-chain SASA (Å²)", "Å²"),
    "sasa_nac_A2": ("NAC SASA (Å²)", "Å²"),
    "nac_beta_fraction": ("NAC β-sheet (%)", "%"),
    "beta_fraction": ("Whole-chain β-sheet (%)", "%"),
    "helix_fraction": ("Whole-chain helix (%)", "%"),
    "unstructured_fraction": ("Whole-chain unstructured (%)", "%"),
}
SS_LABELS = {
    "beta": "β-sheet",
    "helix": "Helix",
    "coil": "Coil",
    "turn": "Turn",
    "bend": "Bend",
}
AA1 = dict(
    ALA="A",
    ARG="R",
    ASN="N",
    ASP="D",
    CYS="C",
    GLN="Q",
    GLU="E",
    GLY="G",
    HIS="H",
    HIP="H",
    HID="H",
    HIE="H",
    ILE="I",
    LEU="L",
    LYS="K",
    MET="M",
    PHE="F",
    PRO="P",
    SER="S",
    THR="T",
    TRP="W",
    TYR="Y",
    VAL="V",
)
DIRS = ["data/core", "data/secondary_structure", "data/matrices", "data/FEL", "qa"]


def source_paths(system):
    base = ROOT / "aa" / system["key"]
    return dict(
        pdb=base / "topology.pdb",
        xtc=base / "trajectory.xtc",
        masses=base / "masses.csv",
        metrics=base / "metrics",
    )


def mkdirs():
    for folder in DIRS:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
