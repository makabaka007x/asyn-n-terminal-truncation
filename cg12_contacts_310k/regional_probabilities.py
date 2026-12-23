"""Whole-slab chain, region and residue-class statistics for Fig. 7 and Figs. S20–S23."""

import numpy as np
import pandas as pd

from cg12_contacts_310k.sample_contacts import (
    BLOCK_NS, FIRST_NS, LAST_NS, N_CHAINS, TYPE_BY_NAME,
)
from settings import NAMES, OUTPUT

CODES = "CPHAO"
EDGES = [0, 6, 40, 60, 95, 140]
REGIONS = {
    name: np.arange(lo, hi)
    for name, lo, hi in zip(["N1", "N2", "N3", "NAC", "CTD"], EDGES, EDGES[1:])
}
N_FRAMES = LAST_NS - FIRST_NS
N_BLOCKS = N_FRAMES // BLOCK_NS
DIRECTED_PAIRS = N_FRAMES * N_CHAINS * (N_CHAINS - 1)


def pair_summary(values, length, *, intrachain):
    """Mean counts per chain, mean pair probability (%) and block SEM (pp)."""
    if intrachain:
        # Unordered pairs, excluding sequence separations of one and two.
        possible = (length - 2) * (length - 3) // 2
    else:
        possible = (N_CHAINS - 1) * length**2
    block_counts = values.reshape(N_BLOCKS, BLOCK_NS, N_CHAINS).mean(axis=(1, 2))
    block_percent = 100 * block_counts / possible
    return values.mean(), block_percent.mean(), block_percent.std(ddof=1) / np.sqrt(N_BLOCKS)


def site_contacts(percent):
    """Expected contacts per residue and ordered chain pair, ignoring absent sites."""
    profile = np.nansum(percent, axis=0) / 100
    profile[np.isnan(percent).all(axis=0)] = np.nan
    return profile


def region_means(prob):
    """Each retained region pair appears once; missing residues remain masked."""
    result = {}
    for i, (a, left) in enumerate(REGIONS.items()):
        for b in list(REGIONS)[i:]:
            values = prob[np.ix_(left, REGIONS[b])]
            if np.isnan(values).all():
                continue
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete region {a}–{b}")
            result[a, b] = values.mean()
    return result


def class_differences(delta, changes, category):
    """Decompose the three largest absolute regional changes for one truncation."""
    ranked = sorted(changes, key=lambda pair: abs(changes[pair]), reverse=True)
    for a, b in ranked[:3]:
        left, right = REGIONS[a], REGIONS[b]
        for x in CODES:
            for y in CODES:
                ia = left[category[left] == x]
                ib = right[category[right] == y]
                sub = delta[np.ix_(ia, ib)]
                if sub.size:
                    yield a, b, x, y, sub.size, sub.mean()


def summarize(directory):
    rows, deltas, inter, intra, types = [], [], [], [], []
    for key in NAMES:
        with np.load(directory / f"{key}.npz") as data:
            if (
                "chains_per_frame" not in data
                or data["chains_per_frame"] != N_CHAINS
                or data["pairs_total"] != DIRECTED_PAIRS
                or "shared_intra" not in data
            ):
                raise ValueError(
                    f"{key}: rerun cg12_contacts_310k.sample_contacts for the whole slab"
                )
            samples = data["samples"]
            prob = 100 * data["contact_map"]
            for label, length, between, within in [
                ("full", len(data["residues"]), samples[:, 4], samples[:, 3]),
                ("common", 100, data["shared"], data["shared_intra"]),
            ]:
                stats = pair_summary(between, length, intrachain=False)
                np.testing.assert_allclose(stats[1], prob[-length:, -length:].mean())
                inter.append([key, label, *stats])
                intra.append([key, label, *pair_summary(within, length, intrachain=True)])

            counts = data["block_types"]
            ns = data["block_observations"]
            pd.DataFrame(dict(
                type=list(CODES),
                mean=counts.sum(0) / ns.sum(),
                sem=(counts / ns[:, None]).std(0, ddof=1) / np.sqrt(N_BLOCKS),
            )).to_csv(directory / f"{key}_types.csv", index=False)
            if key == NAMES[0]:
                wt = prob
                category = np.array([CODES[TYPE_BY_NAME[n]] for n in data["names"]])

        # The marginal profile is the expected contacts per site per ordered chain pair.
        profile = site_contacts(prob)
        # For S21, restrict the WT partner sites to the same retained residues.
        delta = prob - wt
        delta_profile = site_contacts(delta)
        pd.DataFrame(dict(
            residue=np.arange(1, 141), contacts=profile, delta_vs_WT=delta_profile,
        )).to_csv(directory / f"{key}_profile.csv", index=False)

        for (a, b), mean in region_means(prob).items():
            rows.append([key, a, b, len(REGIONS[a]) * len(REGIONS[b]), DIRECTED_PAIRS, mean])
        if key == NAMES[0]:
            continue
        np.savetxt(directory / f"{key}_minus_WT_pp.csv", delta, delimiter=",")
        changes = region_means(delta)
        for (a, b), mean in changes.items():
            deltas.append([key, a, b, len(REGIONS[a]) * len(REGIONS[b]), mean])
        types.extend([key, *row] for row in class_differences(delta, changes, category))

    fields = "construct range contacts_per_chain mean_percent sem"
    for name, records, columns in [
        ("regions", rows, "construct region1 region2 residue_pairs directed_chain_pairs mean_percent"),
        ("delta", deltas, "construct region1 region2 residue_pairs delta_pp_vs_WT"),
        ("classes", types, "construct row_region col_region row_type col_type n_pairs delta_pp_vs_WT"),
        ("summary", inter, fields),
        ("intrachain_summary", intra, fields),
    ]:
        pd.DataFrame(records, columns=columns.split()).to_csv(directory / (name + ".csv"), index=False)


if __name__ == "__main__":
    summarize(OUTPUT / "interchain_contacts")
