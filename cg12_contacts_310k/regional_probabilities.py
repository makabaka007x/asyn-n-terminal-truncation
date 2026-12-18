"""Five-region maps, common-site and residue-class summaries (Figs. 7, S20–S22)."""

import numpy as np
import pandas as pd

from settings import OUTPUT

D = OUTPUT / "interchain_contacts"
codes = list("CPHAO")
groups = [
    "LYS ARG ASP GLU",
    "SER THR ASN GLN",
    "ALA ILE LEU MET VAL",
    "HIS TRP TYR PHE",
    "GLY CYS PRO",
]
lookup = {nm: c for c, g in zip(codes, groups) for nm in g.split()}
chosen = {
    "7-140": [("N2", "N2"), ("NAC", "NAC")],
    "41-140": [("N3", "N3"), ("N3", "CTD"), ("NAC", "CTD")],
}
edges = [0, 6, 40, 60, 95, 140]
ranges = {
    name: np.arange(lo, hi)
    for name, lo, hi in zip(["N1", "N2", "N3", "NAC", "CTD"], edges, edges[1:])
}
rows = []
deltas = []
summary = []
types = []
for u, k in enumerate(["1-140", "7-140", "41-140"]):
    data = np.load(D / f"{k}.npz")
    prob = 100 * data["contact_map"]
    n = data["central_chain_count"]
    denom = n * (n - 1)
    assert len(n) == 2500 and denom.sum() == data["pairs_total"]
    samples = data["samples"]
    if not u:
        wt = prob
        category = np.array([lookup[nm] for nm in data["names"]])
    else:
        delta = prob - wt
        np.savetxt(D / f"{k}_minus_WT_pp.csv", delta, delimiter=",")
    for label, values, m in [
        ("full", samples[:, 4], len(data["residues"])),
        ("common", data["shared"], 100),
    ]:
        counts = np.bincount(
            (samples[:, 0].astype(int) - 501) // 500, weights=values, minlength=5
        )
        block = 100 * counts / denom.reshape(5, 500).sum(1) / m**2
        summary.append(
            [
                k,
                label,
                values.mean(),
                100 * values.sum() / denom.sum() / m**2,
                block.std(ddof=1) / np.sqrt(5),
            ]
        )
    for i, a in enumerate(list(ranges)[u:], u):
        for b in list(ranges)[i:]:
            ix = np.ix_(ranges[a], ranges[b])
            val = prob[ix]
            assert np.isfinite(val).all()
            rows.append([k, a, b, val.size, denom.sum(), val.mean()])
            if not u:
                continue
            deltas.append([k, a, b, val.size, delta[ix].mean()])
            if (a, b) not in chosen[k]:
                continue
            for x in codes:
                for y in codes:
                    ia = ranges[a][category[ranges[a]] == x]
                    ib = ranges[b][category[ranges[b]] == y]
                    sub = delta[np.ix_(ia, ib)]
                    assert sub.size
                    types.append([k, a, b, x, y, sub.size, sub.mean()])
    counts = data["block_types"]
    ns = data["block_observations"]
    pd.DataFrame(
        dict(
            type=codes,
            mean=counts.sum(0) / ns.sum(),
            sem=(counts / ns[:, None]).std(0, ddof=1) / np.sqrt(5),
        )
    ).to_csv(D / f"{k}_types.csv", index=False)
for name, records, fields in [
    (
        "regions",
        rows,
        "construct region1 region2 residue_pairs directed_chain_pairs mean_percent",
    ),
    ("delta", deltas, "construct region1 region2 residue_pairs delta_pp_vs_WT"),
    (
        "classes",
        types,
        "construct row_region col_region row_type col_type n_pairs delta_pp_vs_WT",
    ),
    ("summary", summary, "construct range contacts_per_chain mean_percent sem"),
]:
    pd.DataFrame(records, columns=fields.split()).to_csv(
        D / (name + ".csv"), index=False
    )
