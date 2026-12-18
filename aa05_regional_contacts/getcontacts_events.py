"""Run both event definitions used in the paper. Use the GetContacts Python environment."""

import os
import subprocess
import sys
from pathlib import Path

from aa01_system_setup.constructs import LAST, OUT, SYSTEMS, source_paths

tool = Path(os.environ["GETCONTACTS"]) / "get_dynamic_contacts.py"
for sysinfo in SYSTEMS:
    src = source_paths(sysinfo)
    dst = OUT / "data/getcontacts" / sysinfo["key"]
    dst.mkdir(parents=True, exist_ok=True)
    pdb = src["pdb"]

    def with_element(line):
        if not line.startswith(("ATOM  ", "HETATM")):
            return line
        element = line[12:16].strip().lstrip("0123456789")[0]
        assert element in "CNOSH"
        return line.ljust(80)[:76] + element.rjust(2) + line[78:]

    temp = dst / "elements.pdb"
    temp.write_text("\n".join(map(with_element, pdb.read_text().splitlines())) + "\n")
    for top, kinds, name in [
        (pdb, "vdw sb pc ps ts hb", "contacts_0-400ns.tsv"),
        (temp, "all", "typed.tsv"),
    ]:
        subprocess.run(
            [
                sys.executable,
                str(tool),
                "--topology",
                str(top),
                "--trajectory",
                str(src["xtc"]),
                "--itypes",
                *kinds.split(),
                "--sele",
                "protein and not resname ACE NME NH2",
                "--ligand",
                "none",
                "--solv",
                "none",
                "--cores",
                "4",
                "--beg",
                "0",
                "--end",
                str(LAST),
                "--stride",
                "1",
                "--output",
                str(dst / name),
            ],
            check=True,
        )
