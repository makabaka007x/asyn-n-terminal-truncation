"""Validate the 1 ns release. Run with --quick to skip checksums and most frames."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import XTCFile

from settings import DATA, NAMES


def require(ok, diagnostic):
    if not ok:
        raise ValueError(diagnostic)


def checksums(root):
    seen = set()
    for record in (root / "SHA256SUMS").read_text().splitlines():
        digest, key = record.split("  ", 1)
        path = root / key
        require(root in path.resolve().parents and key not in seen, key)
        seen.add(key)
        with path.open("rb") as handle:
            require(
                hashlib.file_digest(handle, "sha256").hexdigest() == digest,
                f"Checksum mismatch in {key}",
            )
    files = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and not any(v.startswith(".") for v in p.relative_to(root).parts)
    }
    require(
        files == seen | {"SHA256SUMS"},
        f"Unlisted or missing files {files ^ (seen | {'SHA256SUMS'})}",
    )


def check(root, row, quick):
    kind = row["model"]
    k = row["construct"]
    t = int(row["temperature_K"])
    aa = kind == "aa"
    slab = kind == "slab"
    path = root / row["trajectory"]
    top = root / row["topology"]
    first, last, chains, steps_per_ns = (
        (0, 400, 1, 500000) if aa else (1, 3000 if slab else 2500, 100, 100000)
    )
    count = last - first + 1
    n = int(row["sites"])
    require(
        [int(row[a]) for a in ("first_ns", "last_ns", "chains", "stride_ns", "frames")]
        == [first, last, chains, 1, count],
        row,
    )
    if aa:
        atoms = [
            s
            for s in top.read_text().splitlines()
            if s.startswith(("ATOM  ", "HETATM"))
        ]
        with (path.parent / "masses.csv").open() as stream:
            masses = list(csv.DictReader(stream))
        require(
            len(atoms) == len(masses) == n
            and n == dict(zip(NAMES, [2021, 1917, 1425]))[k],
            top,
        )
        for i, (atom, r) in enumerate(zip(atoms, masses), 1):
            require(
                int(r["atom_index"]) == i
                and atom[12:16].strip() == r["name"]
                and int(atom[22:26]) == int(r["resid"])
                and atom[17:20].strip() == r["resname"]
                and float(r["mass_Da"]) > 0,
                top,
            )
        require(
            [int(a[22:26]) for a in atoms if a[12:16].strip() == "CA"]
            == list(range(int(k.split("-")[0]), 141)),
            top,
        )
    else:
        spec = json.loads((root / "cg/chains" / f"{k}.json").read_text())
        length = len(spec["names"])
        atoms = [
            s.split() for s in top.read_text().splitlines() if s.startswith("ATOM ")
        ]
        require(
            len(atoms) == n == chains * length
            and len(spec["mass_Da"]) == length == 141 - spec["first"],
            top,
        )
        for i, atom in enumerate(atoms):
            j = i % length
            require(
                atom[3] == "CA"
                and atom[5] == spec["names"][j]
                and int(atom[21]) == j + spec["first"]
                and atom[6] == f"C{1 + i // length:03}",
                top,
            )
        expected = (
            np.diag([15, 15, 150])
            if slab
            else np.eye(3)
            * json.loads((path.parent / "target.json").read_text())["side_nm"]
        )
        require((path.parent / "pressure.csv.gz").is_file(), path)
    with XTCFile(str(path)) as trajectory:
        require(len(trajectory) == count, path)
        for idx in [0, count // 2, count - 1] if quick else range(count):
            if quick:
                trajectory.seek(idx)
            frame = trajectory.read()
            ns = first + idx
            require(
                frame.step == steps_per_ns * ns and abs(frame.time - 1000 * ns) < 0.5,
                (path, ns, frame.time),
            )
            require(
                frame.x.shape == (n, 3)
                and np.isfinite(frame.x).all()
                and np.linalg.det(frame.box) > 0,
                (path, ns),
            )
            if not aa:
                require(
                    np.allclose(frame.box, expected, atol=2e-4, rtol=0),
                    (path, ns, frame.box),
                )
    print(f"OK {kind} {k} {t} K, {count} frames", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=DATA)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.quick:
        checksums(root)
    with (root / "trajectories.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {
        (model, k, t)
        for model, temps in [
            ("aa", [300]),
            ("slab", range(290, 361, 10)),
            ("cube", [310]),
        ]
        for k in NAMES
        for t in temps
    }
    require(
        len(rows) == len(expected) == len(set(r["trajectory"] for r in rows))
        and {(r["model"], r["construct"], int(r["temperature_K"])) for r in rows}
        == expected,
        "Unexpected trajectory inventory",
    )
    total = sum(check(root, row, args.quick) for row in rows)
    print(f"Inventory covers {len(rows)} trajectories and {total:,} frames")


if __name__ == "__main__":
    main()
