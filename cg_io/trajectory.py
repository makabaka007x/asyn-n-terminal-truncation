"""Read the deposited CG frames in nm and use the OpenABC bead masses."""

import json

import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from settings import DATA

NS = 100_000
BOX = np.array([15.0, 15.0, 150.0])


def chain(name):
    data = json.loads((DATA / "cg/chains" / f"{name}.json").read_text())
    return data, np.asarray(data["mass_Da"])


def frames(directory, first_ns, last_ns, box):
    with XTCFile(str(directory / "trajectory.xtc")) as reader:
        reader.seek(first_ns - 1)
        for ns in range(first_ns, last_ns + 1):
            frame = reader.read()
            if (
                frame.step != ns * NS
                or abs(frame.time - 1000 * ns) > 0.5
                or not np.isfinite(frame.x).all()
            ):
                raise ValueError(f"Bad coordinates or clock at {ns} ns in {directory}")
            if not np.allclose(frame.box, np.diag(box), rtol=0, atol=2e-4):
                raise ValueError(f"Unexpected unit cell at {ns} ns")
            yield ns, frame.x


def periodic_tree(positions, box):
    wrapped = np.remainder(np.asarray(positions, dtype=np.float64), box)
    # A small negative coordinate can round to the upper edge after wrapping.
    wrapped[wrapped >= box] = 0.0
    return cKDTree(wrapped, boxsize=box)


def neighbors(xyz, box, cutoff=0.85):
    pairs = periodic_tree(xyz.reshape(-1, 3), box).query_pairs(
        cutoff, output_type="ndarray"
    )
    n = xyz.shape[1]
    return pairs, pairs[:, 0] // n, pairs[:, 1] // n


def whole(xyz, box):
    delta = np.diff(xyz, axis=1)
    delta -= box * np.rint(delta / box)
    return np.concatenate((xyz[:, :1], xyz[:, :1] + np.cumsum(delta, axis=1)), axis=1)


def openabc_centered_z(chains, box, masses):
    com = np.average(chains, axis=1, weights=masses)
    pairs = periodic_tree(com, box).query_pairs(5.0, output_type="ndarray")
    graph = csr_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(len(chains), len(chains)),
    )
    _, groups = connected_components(graph, directed=False)
    z = com[groups == np.bincount(groups).argmax(), 2]
    length = box[2]
    anchor = np.angle(np.exp(2j * np.pi * z / length).mean()) * length / (2 * np.pi)
    center = anchor + ((z - anchor + length / 2) % length - length / 2).mean()
    return (chains[:, :, 2].ravel() - center + length / 2) % length - length / 2
