"""Build one rigidly packed 100-chain input for each construct."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from settings import OUTPUT

ROOT = OUTPUT / "cg_simulation"
CLUSTER = OUTPUT / "cluster"
CENTERS = CLUSTER / "representatives"
STATS = CLUSTER / "assignments"
SIDE = 38.0
GRID = (5, 5, 4)
MIN_DISTANCE = 1.0


def pack(coordinates, copies, seed):
    grid = np.array(list(product(*[(np.arange(n) + 0.5) * SIDE / n for n in GRID])))
    displacement = grid[:, None] - grid[None, :]
    distances = np.linalg.norm(
        displacement - SIDE * np.rint(displacement / SIDE), axis=-1
    )
    preference = np.minimum(distances, 12) ** 4
    rng = np.random.default_rng(seed)
    radii = {key: np.linalg.norm(xyz, axis=1).max() for key, xyz in coordinates.items()}
    clusters = sorted(copies, key=radii.get, reverse=True)

    for _ in range(3):
        order = rng.permutation(len(grid))
        for i in range(1, len(grid)):
            best = i + np.argmax(preference[np.ix_(order[i:], order[:i])].sum(axis=1))
            order[i], order[best] = order[best], order[i]

        positions, rotations = [], []
        tree = None
        for cluster, site in zip(clusters, order):
            for _ in range(8):
                matrices = Rotation.random(64, random_state=rng).as_matrix()
                candidates = (
                    np.einsum("aij,bj->abi", matrices, coordinates[cluster])
                    + grid[site]
                )
                scores = (
                    tree.query(
                        (candidates % SIDE).reshape(-1, 3), distance_upper_bound=3
                    )[0]
                    .reshape(len(candidates), -1)
                    .min(axis=1)
                    if tree is not None
                    else np.ones(len(candidates))
                )
                best = np.argmax(scores)
                if scores[best] >= MIN_DISTANCE:
                    positions.append(candidates[best])
                    rotations.append(matrices[best])
                    tree = cKDTree(np.vstack(positions) % SIDE, boxsize=SIDE)
                    break
            else:
                break
        if len(positions) != len(grid):
            continue

        xyz = np.array(positions)
        np.testing.assert_allclose(xyz.mean(axis=1), grid[order])
        points = xyz.reshape(-1, 3) % SIDE
        pairs = tree.query_pairs(3.0, output_type="ndarray")
        cross = pairs[pairs[:, 0] // xyz.shape[1] != pairs[:, 1] // xyz.shape[1]]
        delta = points[cross[:, 0]] - points[cross[:, 1]]
        nearest = np.linalg.norm(delta - SIDE * np.rint(delta / SIDE), axis=1).min(
            initial=3.0
        )
        if nearest < MIN_DISTANCE:
            raise ValueError(f"seed {seed}: cross-chain separation {nearest:.4f} nm")
        return (
            xyz.tolist(),
            clusters,
            grid[order].tolist(),
            np.array(rotations).tolist(),
            float(nearest),
        )
    raise ValueError(
        f"seed {seed}: could not pack {len(grid)} chains in a {SIDE:g} nm cube"
    )


def prepare(name, seed, output_root=ROOT):
    out = output_root / "inputs" / name
    out.mkdir(parents=True, exist_ok=True)
    with (STATS / name / "cluster_statistics.csv").open() as handle:
        counts = {int(r["cluster"]): int(r["n_frames"]) for r in csv.DictReader(handle)}
    total = sum(counts.values())
    if total != 7501 or sorted(counts) != list(range(1, 11)):
        raise ValueError(
            "Simulation setup requires original 7,501-frame K10 assignments and centers. The 1 ns clustering demonstration cannot supply them."
        )
    quotas = {k: v * 100 // total for k, v in counts.items()}
    order = sorted(counts, key=lambda k: (-((counts[k] * 100) % total), k))
    for k in order[: 100 - sum(quotas.values())]:
        quotas[k] += 1
    source = {}
    coordinates = {}
    first = int(name.split("-")[0])
    for k in sorted(counts):
        path = CENTERS / name / f"C{k:02}" / "representative.pdb"
        raw = path.read_bytes()
        rows = [
            l[:17] + "HIS" + l[20:] if l[17:20] in ("HIP", "HID", "HIE") else l
            for l in raw.decode().splitlines()
            if l.startswith("ATOM  ") and l[12:16].strip() == "CA"
        ]
        assert [int(l[22:26]) for l in rows] == list(range(first, 141))
        names = [l[17:20] for l in rows]
        if k == 1:
            seq = names
            (out / "monomer.pdb").write_text("\n".join(rows) + "\nTER\nEND\n")
        assert seq == names
        xyz = np.array(
            [[float(l[j : j + 8]) * 0.1 for j in (30, 38, 46)] for l in rows]
        )
        coordinates[k] = xyz - xyz.mean(axis=0)
        source[k] = {
            "path": str(path.relative_to(ROOT.parents[1])),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    copies = [k for k in sorted(quotas) for _ in range(quotas[k])]
    positions, clusters, centers, rotations, nearest = pack(coordinates, copies, seed)
    assert Counter(clusters) == quotas
    payload = dict(
        name=name,
        seed=seed,
        side_nm=SIDE,
        first=first,
        names=seq,
        sources=source,
        quotas=quotas,
        clusters=clusters,
        positions_nm=positions,
        grid=GRID,
        grid_centers_nm=centers,
        rotations=rotations,
        min_interchain_nm=nearest,
    )
    (out / "packed.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(name, len(positions), len(positions) * len(seq), quotas, f"{nearest:.5f} nm")


if __name__ == "__main__":
    constructs = ("1-140", "7-140", "41-140")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--constructs", nargs="+", choices=constructs, default=constructs
    )
    parser.add_argument("--base-seed", type=int, default=602606)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    for construct in args.constructs:
        prepare(
            construct, args.base_seed + constructs.index(construct), args.output_root
        )
