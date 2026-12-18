from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from aa01_system_setup.constructs import AA1, DT, DT_PS, FIRST, LAST, NFRAMES, OUT

T = OUT / "data/regional"
T.mkdir(exist_ok=True, parents=True)
raw = OUT / "data/getcontacts"
keys = ["1-140", "7-140", "41-140"]
types = ["vdw", "hb", "hp", "sb", "pc", "pi", "hbbb", "hbss"]
names = ["N1", "N2", "N3", "NAC", "CTD"]
regions = ["N3–NAC", "N3–CTD", "NAC–CTD"]
reg = np.searchsorted([6, 40, 60, 95, 140], np.arange(141)).tolist()
cols = {(2, 3): 0, (2, 4): 1, (3, 4): 2}
alias = {
    b"vdw": 0,
    b"hbbb": 1,
    b"hbsb": 1,
    b"hbss": 1,
    b"hp": 2,
    b"sb": 3,
    b"pc": 4,
    b"ps": 5,
    b"ts": 5,
}


@lru_cache(None)
def resid(s):
    return int(s.split(b":")[2])


def run(k):
    u = keys.index(k)
    path = raw / k / "typed.tsv"
    r = np.zeros((3, NFRAMES, 6), np.int32)
    shared = np.zeros((NFRAMES, 8), np.int32)
    whole = np.zeros((NFRAMES, 6), np.int32)

    contact = np.zeros((5, 5, 6), int)
    nm = {}
    events = set()
    pairs = Counter()
    last = FIRST - 1

    def flush(t):
        f = t - FIRST
        for cat, i, j in events:
            a, b = reg[i], reg[j]
            if a >= 2:
                shared[f, cat] += 1
                pairs[cat, i, j] += 1
            if cat >= 6:
                continue
            whole[f, cat] += 1
            contact[a, b, cat] += 1
            col = cols.get((a, b))
            if col is not None:
                r[col, f, cat] += 1
        events.clear()

    with path.open("rb") as f:
        assert f"total_frames:{LAST + 1}".encode() in next(f)
        next(f)
        for ln in f:
            t, ty, atom1, atom2 = ln.split()[:4]
            t = int(t)
            if t < FIRST:
                continue
            if t != last:
                assert t == last + 1
                flush(last)
                last = t
            i, j = sorted((resid(atom1), resid(atom2)))
            assert int(k.split("-")[0]) <= i < j <= 140

            for atom in (atom1, atom2):
                pos = resid(atom)
                if pos not in nm:
                    nm[pos] = AA1[atom.split(b":")[1].decode()] + str(pos)
            events.add((alias[ty], i, j))
            if ty == b"hbbb":
                events.add((6, i, j))
            if ty == b"hbss":
                events.add((7, i, j))
    flush(last)
    assert last == LAST
    np.testing.assert_array_equal(contact.sum((0, 1)), whole.sum(0))
    np.testing.assert_array_equal(contact[2:, 2:].sum((0, 1)), shared[:, :6].sum(0))
    pd.DataFrame(
        dict(
            time_ns=np.arange(FIRST, LAST + 1) * DT,
            total_without_hp=whole[:, [0, 1, 3, 4, 5]].sum(1),
            hb=whole[:, 1],
        )
    ).to_csv(T / f"{k}_window_counts.csv", index=False)
    pd.DataFrame(
        [
            (k, types[c], i, j, nm[i], nm[j], v / NFRAMES)
            for (c, i, j), v in pairs.items()
        ],
        columns=[
            "system",
            "interaction",
            "residue_i",
            "residue_j",
            "label_i",
            "label_j",
            "frequency",
        ],
    ).to_csv(T / f"{k}_frequency.csv", index=False)
    rows = []
    for (c, i, j), v in pairs.items():
        q = cols.get((reg[i], reg[j]))
        if q is not None and c < 6:
            rows.append(
                (regions[q], k, types[c], nm[i] + "–" + nm[j], v, v * 100 / NFRAMES)
            )
    matrix = np.full((5, 5), np.nan)
    tbl = []
    for i in range(u, 5):
        for j in range(i, 5):
            vals = contact[i, j] / NFRAMES
            matrix[i, j] = matrix[j, i] = vals.sum()
            tbl.append([names[i], names[j], *vals, vals.sum()])
    pd.DataFrame(matrix, index=names, columns=names).to_csv(T / (k + "_matrix.csv"))
    pd.DataFrame(tbl, columns=["region1", "region2", *types[:6], "total"]).to_csv(
        T / (k + "_by_type.csv"), index=False
    )
    print(
        k,
        "matrix",
        matrix.round(2),
        "\nregional max",
        r.sum(-1).max(1),
        "hb",
        r.mean(1)[:, 1],
        "common",
        shared.mean(0),
        "max",
        shared[:, :6].sum(1).max(),
        shared[:, 1].max(),
        flush=True,
    )
    return r, shared, rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        out = list(pool.map(run, keys))
    r = np.stack([a[0] for a in out], axis=1)
    np.save(T / "frames.npy", r)
    b = np.stack([a[1] for a in out])
    np.save(T / "common.npy", b)
    tab = pd.DataFrame(
        sum([a[2] for a in out], []),
        columns=["region", "system", "type", "pair", "frames", "percent"],
    )
    tab.to_csv(T / "pairs.csv", index=False)
    ranked = []
    for region in regions:
        s = (
            tab[(tab.region == region) & tab.type.isin(["hb", "pc", "pi", "sb"])]
            .pivot(index=["type", "pair"], columns="system", values="percent")
            .fillna(0)[keys]
        )
        top = s.loc[s.max(axis=1).nlargest(8).index].reset_index()
        top["region"] = region
        print(top.round(2))
        ranked.append(top)
    pd.concat(ranked).to_csv(T / "ranked.csv", index=False)
    f = pd.concat([pd.read_csv(T / f"{k}_frequency.csv") for k in keys])
    allrank = []
    for cat in ["sb", "pi", "pc"]:
        a = (
            f[f.interaction == cat]
            .pivot(
                index=["residue_i", "residue_j", "label_i", "label_j"],
                columns="system",
                values="frequency",
            )
            .fillna(0)[keys]
            * 100
        )
        hi = a.max(axis=1)
        q = a.loc[hi[hi > 2].nlargest(15).index].reset_index()
        q["category"] = cat
        allrank.append(q)
        print(cat, len(q), q[keys].max().max(), (q.label_i + "–" + q.label_j).to_list())
    pd.concat(allrank).to_csv(T / "shared.csv", index=False)
    blocks = []
    for j, k in enumerate(keys):
        for region, arr, cols0 in [
            ("NAC_CTD", r[2, j], types[:6]),
            ("common_41_140", b[j], types),
        ]:
            means = np.stack(
                [
                    part.mean(0)
                    for part in np.split(arr, np.arange(1, 6) * (50000 // DT_PS))
                ]
            )
            for name, avg, sem in zip(
                cols0, arr.mean(0), means.std(0, ddof=1) / np.sqrt(6)
            ):
                blocks.append([k, region, name, avg, sem])
    pd.DataFrame(
        blocks, columns=["system", "region", "type", "mean", "sem_50ns"]
    ).to_csv(T / "blocks.csv", index=False)
    stats = []
    for n, k in enumerate(keys):
        y = pd.read_csv(
            OUT / "data/core" / f"{k}_per_frame_0-400ns.csv"
        ).sasa_nac_A2.to_numpy()[FIRST:]
        x = r[2, n].sum(-1)
        stats.append([k, x.mean(), np.corrcoef(x, y)[0, 1]])
    pd.DataFrame(stats, columns=["system", "mean_NAC_CTD", "r_NAC_SASA"]).to_csv(
        T / "NAC_CTD.csv", index=False
    )
