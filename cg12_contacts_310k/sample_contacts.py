"""Whole-slab intrachain and interchain contacts at 310 K (Fig. 7 and Figs. S20–S23)."""

import numpy as np

from cg08_model_assembly.trajectory import (
    BOX,
    chain,
    frames,
    neighbors,
    whole,
)
from settings import DATA, NAMES, OUTPUT

FIRST_NS, LAST_NS = 500, 3000

BLOCK_NS = 500
CUTOFF_NM = 0.85
N_CHAINS = 100
COMMON_FIRST = 41
TYPES = (
    ("Charged", "LYS ARG ASP GLU"),
    ("Polar", "SER THR ASN GLN"),
    ("Hydrophobic", "ALA ILE LEU MET VAL"),
    ("Aromatic", "HIS TRP TYR PHE"),
    ("Other", "GLY CYS PRO"),
)
TYPE_BY_NAME = {
    token: index for index, (_, names) in enumerate(TYPES) for token in names.split()
}


def sampled_frames(directory, first_ns=FIRST_NS + 1, last_ns=LAST_NS):
    yield from frames(directory, first_ns, last_ns, BOX)


def contact_counts(chains, residues):
    """Return full and common per-chain counts and the two interchain site indices."""
    n, length, _ = chains.shape
    pairs, left, right = neighbors(chains, BOX, cutoff=CUTOFF_NM)
    i, j = (pairs % length).T
    inter = left != right
    intra = ~inter & (np.abs(j - i) > 2)
    common = (residues[i] >= COMMON_FIRST) & (residues[j] >= COMMON_FIRST)

    def endpoints(mask):
        # Each interchain contact contributes to both chains, even for i == j.
        return np.bincount(np.r_[left[mask], right[mask]], minlength=n)

    return (
        endpoints(inter),
        endpoints(inter & common),
        np.bincount(left[intra], minlength=n),
        np.bincount(left[intra & common], minlength=n),
        i[inter],
        j[inter],
    )


def analyze(construct, output):
    directory = DATA / "cg/slab" / construct / "310K"
    data, mass = chain(construct)
    residue_count = len(mass)
    indices = np.arange(data["first"] - 1, 140)
    assert residue_count == len(indices)
    names = np.asarray(data["names"])
    types = np.asarray([TYPE_BY_NAME[name] for name in names])
    counts = np.zeros((residue_count, residue_count), dtype=np.int64)
    block_types = np.zeros(
        ((LAST_NS - FIRST_NS) // BLOCK_NS, len(TYPES)), dtype=np.int64
    )
    block_observations = np.zeros(len(block_types), dtype=np.int64)
    pairs_total = 0
    samples = []
    shared = []
    shared_intra = []
    residues = indices + 1
    chain_ids = np.arange(1, N_CHAINS + 1)
    observed = []

    for ns, frame in sampled_frames(directory):
        assert frame.shape == (N_CHAINS * residue_count, 3)
        chains = whole(frame.astype(np.float64).reshape(N_CHAINS, residue_count, 3), BOX)
        com = np.average(chains, axis=1, weights=mass)
        observed.append(ns)
        displacements = chains - com[:, None, :]
        rg = np.sqrt(np.average((displacements**2).sum(axis=2), axis=1, weights=mass))
        (
            per_chain_inter, common_inter, per_chain_intra, common_intra,
            residue_i, residue_j,
        ) = contact_counts(chains, residues)
        shared.append(common_inter)
        shared_intra.append(common_intra)
        bin_indices = np.r_[
            residue_i * residue_count + residue_j, residue_j * residue_count + residue_i
        ]
        counts += np.bincount(bin_indices, minlength=residue_count**2).reshape(
            counts.shape
        )
        block = (ns - FIRST_NS - 1) // BLOCK_NS
        block_types[block] += np.bincount(
            types[np.r_[residue_i, residue_j]], minlength=len(TYPES)
        )
        block_observations[block] += N_CHAINS
        pairs_total += N_CHAINS * (N_CHAINS - 1)

        samples.append(
            np.column_stack(
                (
                    np.full(N_CHAINS, ns),
                    chain_ids,
                    rg,
                    per_chain_intra,
                    per_chain_inter,
                )
            )
        )
        if ns % 500 == 0:
            print(f"{construct}: processed through {ns} ns", flush=True)

    np.testing.assert_array_equal(observed, np.arange(FIRST_NS + 1, LAST_NS + 1))
    assert pairs_total == len(observed) * N_CHAINS * (N_CHAINS - 1)
    assert (block_observations == N_CHAINS * BLOCK_NS).all()
    common = residues >= COMMON_FIRST
    assert counts[np.ix_(common, common)].sum() == np.sum(shared)
    samples = np.concatenate(samples)
    assert samples[:, 4].sum() == counts.sum() == block_types.sum()
    assert len(samples) == block_observations.sum()
    assert np.array_equal(counts, counts.T)
    contact_map = np.full((140, 140), np.nan)
    contact_map[np.ix_(indices, indices)] = counts / pairs_total
    reference_index = int(np.abs(samples[:, 2] - np.median(samples[:, 2])).argmin())
    state = samples[reference_index]
    representative_ns, chain_id = int(state[0]), int(state[1])
    _, representative_frame = next(
        sampled_frames(directory, representative_ns, representative_ns)
    )
    representative = whole(
        representative_frame.astype(np.float64).reshape(N_CHAINS, residue_count, 3), BOX
    )[chain_id - 1]
    representative -= np.average(representative, axis=0, weights=mass)
    rg_recomputed = np.sqrt(np.average((representative**2).sum(axis=1), weights=mass))
    np.testing.assert_allclose(rg_recomputed, state[2])

    filenames = sorted(path.name for path in directory.glob("*.xtc"))
    np.savez_compressed(
        output / f"{construct}.npz",
        samples=samples,
        shared=np.concatenate(shared),
        contact_map=contact_map,
        block_types=block_types,
        block_observations=block_observations,
        pairs_total=pairs_total,
        residues=residues,
        names=names,
        source_xtcs=filenames,
        shared_intra=np.concatenate(shared_intra),
        chains_per_frame=N_CHAINS,
        representative=representative,
        representative_ns=representative_ns,
        representative_chain_id=chain_id,
    )
    print(
        f"{construct}: {len(observed)} frames, {len(samples)} chain observations, "
        f"{pairs_total} directed chain-pair observations, {int(counts.sum())} contact endpoints",
        flush=True,
    )


if __name__ == "__main__":
    output = OUTPUT / "interchain_contacts"
    output.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        analyze(name, output)
