#!/usr/bin/env python3
"""Mark protein and cap atom types as hot in a flattened GROMACS topology."""

import argparse
import json
from pathlib import Path

DEFAULT_COLD = {"SOL", "WAT", "HOH", "TIP3", "NA", "CL", "K", "CA", "MG", "ZN"}


def parse_names(text):
    return {
        token.strip().upper()
        for token in text.replace(";", ",").split(",")
        if token.strip()
    }


def mark_topology(input_path, output_path, cold_residues):
    section = ""
    marked = 0
    marked_residues = set()
    cold_atom_definitions = 0
    output = []
    for raw in input_path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped.strip("[] ").lower()
            output.append(raw)
            continue
        if section != "atoms" or not stripped or stripped.startswith(("#", ";")):
            output.append(raw)
            continue
        main, separator, comment = raw.partition(";")
        fields = main.split()
        if len(fields) < 8:
            output.append(raw)
            continue
        try:
            int(fields[0])
        except ValueError:
            output.append(raw)
            continue
        residue = fields[3].upper()
        if residue in cold_residues:
            cold_atom_definitions += 1
            output.append(raw)
            continue
        if not fields[1].endswith("_"):
            fields[1] += "_"
            marked += 1
        marked_residues.add(residue)
        rebuilt = "{:>8s} {:<14s} {:>6s} {:<8s} {:<8s} {:>6s} {:>14s} {:>12s}".format(
            *fields[:8]
        )
        if len(fields) > 8:
            rebuilt += " " + " ".join(fields[8:])
        if separator:
            rebuilt += " ;" + comment
        output.append(rebuilt)
    output_path.write_text("\n".join(output) + "\n", encoding="utf-8")
    return {
        "marked_hot_atom_definitions": marked,
        "marked_residue_names": sorted(marked_residues),
        "cold_atom_definitions": cold_atom_definitions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-hot-atoms", required=True, type=int)
    parser.add_argument("--cold-residues", default=",".join(sorted(DEFAULT_COLD)))
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = mark_topology(args.input, args.output, parse_names(args.cold_residues))
    report["expected_hot_atom_definitions"] = args.expected_hot_atoms
    report["status"] = (
        "pass"
        if report["marked_hot_atom_definitions"] == args.expected_hot_atoms
        else "fail"
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "pass":
        raise SystemExit(
            "Marked {} hot atoms; expected {}".format(
                report["marked_hot_atom_definitions"], args.expected_hot_atoms
            )
        )
    print(
        "Marked {} hot atoms; solvent and ions remain cold.".format(
            args.expected_hot_atoms
        )
    )


if __name__ == "__main__":
    main()
