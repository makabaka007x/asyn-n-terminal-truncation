import re

import pandas as pd
import pymupdf

from settings import DATA, OUTPUT

B = OUTPUT / "experimental_validation"
d = pymupdf.open(B / "data/experimental/roche2013_400_SI.pdf")
rows = []
section = None
for ip, page in enumerate(d):
    for line in page.get_text(sort=True).splitlines():
        if "Table S1:" in line:
            section = "N"
        elif "Table S2:" in line:
            section = "HN"
        elif "Table S3 " in line:
            section = "carbon"
        elif "Table S4." in line:
            section = None
        if section is None:
            continue
        fields = line.split()
        if not fields or not re.fullmatch(r"[A-Z]\d+", fields[0]):
            continue
        if len(fields) < 3:
            continue
        label = fields[0]
        aa = label[0]
        resid = int(label[1:])
        nums = [float(v) for v in fields[1:]]
        if section in ["N", "HN"]:
            if len(nums) != 9:
                raise ValueError((label, section, nums))
            rows.append(
                dict(
                    residue=resid,
                    residue_name=aa,
                    atom=section,
                    experimental_ppm=nums[0],
                    precision_ppm=0.01 if section == "N" else 0.001,
                    table="S1" if section == "N" else "S2",
                    pdf_page=ip + 1,
                )
            )
        else:
            if aa == "G":
                if len(nums) != 4:
                    raise ValueError((label, nums))
                kinds = [("CA", nums[0]), ("C", nums[2])]
            else:
                if len(nums) not in [4, 6]:
                    raise ValueError((label, nums))
                if len(nums) == 4 and resid != 140:
                    raise ValueError("Unexpected missing C")
                kinds = [("CA", nums[0]), ("CB", nums[2])]
                if len(nums) == 6:
                    kinds.append(("C", nums[4]))
            for atom, value in kinds:
                rows.append(
                    dict(
                        residue=resid,
                        residue_name=aa,
                        atom=atom,
                        experimental_ppm=value,
                        precision_ppm=0.01,
                        table="S3",
                        pdf_page=ip + 1,
                    )
                )
f = pd.DataFrame(rows)
if f.duplicated(["residue", "atom"]).any():
    raise ValueError("Duplicate assignments")
pdb = DATA / "aa/1-140/topology.pdb"
aa = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "HIP": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
seq = {
    int(l[22:26]): aa[l[17:20]]
    for l in pdb.read_text().splitlines()
    if l.startswith("ATOM") and l[12:16].strip() == "CA"
}
for r in f.itertuples():
    if seq[r.residue] != r.residue_name:
        raise ValueError("Residue mapping mismatch")
f["source"] = "Roche et al. 2013, SI Tables S1-S3"
f["temperature_K"] = 288.0
f["pH"] = 6.0
f["pressure_bar"] = 1.0
f["N_terminal_acetylation"] = True
f.to_csv(B / "data/experimental/Roche2013_AcWT_1bar_chemical_shifts.csv", index=False)
# CheSPI local NMRSTAR input, retains raw assignments and source conditions.
sequence = "".join(seq[i] for i in range(1, 141))
star = [
    "data_Roche2013_AcWT",
    "save_entity",
    "_Entity.Sf_category entity",
    "_Entity.ID 1",
    "_Entity.Polymer_seq_one_letter_code",
    ";",
    sequence,
    ";",
    "save_",
    "save_conditions",
    "_Sample_condition_list.Sf_category sample_conditions",
    "loop_",
    "_Sample_condition_variable.Type",
    "_Sample_condition_variable.Val",
    "_Sample_condition_variable.Val_units",
    "temperature 288 K",
    "pH 6.0 pH",
    "ionic_strength 0.02 M",
    "stop_",
    "save_",
    "save_shifts",
    "_Assigned_chem_shift_list.Sf_category assigned_chemical_shifts",
    "loop_",
    "_Atom_chem_shift.ID",
    "_Atom_chem_shift.Seq_ID",
    "_Atom_chem_shift.Comp_ID",
    "_Atom_chem_shift.Atom_ID",
    "_Atom_chem_shift.Atom_type",
    "_Atom_chem_shift.Val",
    "_Atom_chem_shift.Val_err",
    "_Atom_chem_shift.Ambiguity_code",
]
inv = {v: k for k, v in aa.items() if k != "HIP"}
for i, r in enumerate(f.itertuples()):
    star.append(
        f"{i + 1} {r.residue} {inv[r.residue_name]} {'H' if r.atom == 'HN' else r.atom} {'H' if r.atom == 'HN' else r.atom[0]} {r.experimental_ppm} {r.precision_ppm} 1"
    )
star += ["stop_", "save_"]
(B / "data/experimental/Roche2013_AcWT.str").write_text("\n".join(star) + "\n")
print(f.groupby("atom").size().to_dict())
print("Residues", f.residue.min(), f.residue.max(), "rows", len(f))
