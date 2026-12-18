"""50 ns block SEM for structural composition, preserving partial windows and all frames."""

from functools import lru_cache

import numpy as np
import pandas as pd

from aa01_system_setup.constructs import DT, OUT, STATE_CODES, SYSTEMS


def block_sem(times, values, start, end, block_ns=50.0):
    times = np.asarray(times, float)
    values = np.asarray(values, float)
    chosen = (times >= start) & ((times <= end) if end == 400 else (times < end))
    times = times[chosen]
    values = values[chosen]
    edges = np.r_[np.arange(start, end, block_ns), end]
    ids = np.minimum(np.searchsorted(edges, times, side="right") - 1, len(edges) - 2)
    rows = []
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        sample = values[ids == i]
        if not len(sample):
            raise ValueError("Empty time block")
        rows.append(
            dict(
                block_index=i + 1,
                start_ns=left,
                end_ns=right,
                duration_ns=right - left,
                n_frames=len(sample),
                mean=float(sample.mean()),
                right_endpoint_included=bool(i == len(edges) - 2 and end == 400),
            )
        )
    if sum(r["n_frames"] for r in rows) != len(values):
        raise ValueError("Frame allocation failed")
    lengths = np.array([r["duration_ns"] for r in rows])
    means = np.array([r["mean"] for r in rows])
    center = float(np.average(means, weights=lengths))
    # Inverse-variance weights proportional to duration; reduces exactly to
    # sample SD(block means)/sqrt(K) for equal-duration blocks.
    sem = float(
        np.sqrt(
            np.sum(lengths * (means - center) ** 2) / ((len(rows) - 1) * lengths.sum())
        )
    )
    return dict(
        mean=float(values.mean()),
        frame_sd=float(values.std(ddof=1)),
        block_sem=sem,
        n_frames=len(values),
        n_blocks=len(rows),
        nominal_block_ns=block_ns,
        partial_block_ns=float(lengths[-1]) if lengths[-1] < block_ns else 0.0,
        window_start_ns=start,
        window_end_ns=end,
        error_definition=f"{block_ns:g} ns block SEM; duration-weighted if final block is partial",
    ), rows


@lru_cache(maxsize=None)
def region_frames(scope):
    tables = {}
    for system in SYSTEMS:
        if scope == "whole":
            data = pd.read_csv(OUT / f"data/core/{system['key']}_per_frame_0-400ns.csv")
            table = pd.DataFrame(
                dict(
                    time_ns=data.time_ns,
                    **{s: data[f"{s}_fraction"] * 100 for s in STATE_CODES},
                )
            )
        else:
            start, end = (61, 95) if scope == "NAC_61-95" else (41, 140)
            with np.load(
                OUT
                / f"data/secondary_structure/{system['key']}_assignments_0-400ns.npz"
            ) as data:
                residues = data["biological_residues"]
                mask = (residues >= start) & (residues <= end)
                if not np.array_equal(residues[mask], np.arange(start, end + 1)):
                    raise ValueError("Residue mapping failed")
                codes = data["codes"][:, mask]
            fractions = {
                s: np.isin(codes, allowed).mean(axis=1) * 100
                for s, allowed in STATE_CODES.items()
            }
            if not np.allclose(sum(fractions.values()), 100):
                raise ValueError("Fractions do not sum to 100%")
            table = pd.DataFrame(dict(time_ns=np.arange(len(codes)) * DT, **fractions))
        tables[system["key"]] = table
    return tables


@lru_cache(maxsize=None)
def composition_estimates(scope, window):
    start, end = map(float, window.removesuffix("ns").split("-"))
    summaries = []
    blocks = []
    for key, table in region_frames(scope).items():
        for state in STATE_CODES:
            estimate, records = block_sem(table.time_ns, table[state], start, end)
            summaries.append(
                dict(system=key, state=state, scope=scope, window=window, **estimate)
            )
            blocks.extend(
                dict(system=key, state=state, scope=scope, window=window, **r)
                for r in records
            )
    table = pd.DataFrame(summaries)
    filename = (
        f"data/secondary_structure/composition_{scope}_{window}_50ns_block_SEM.csv"
    )
    table.to_csv(OUT / filename, index=False)
    pd.DataFrame(blocks).to_csv(
        OUT / filename.replace(".csv", "_blocks.csv"), index=False
    )
    return table, filename


if __name__ == "__main__":
    for w in ("100-400ns", "100-250ns", "250-400ns"):
        composition_estimates("whole", w)
    composition_estimates("NAC_61-95", "100-400ns")
    rows = []
    for system in SYSTEMS:
        k = system["key"]
        d = np.load(OUT / f"data/secondary_structure/{k}_assignments_0-400ns.npz")
        for name, lo, hi in [
            ("N1", 1, 6),
            ("N2", 7, 40),
            ("N3", 41, 60),
            ("NAC", 61, 95),
            ("CTD", 96, 140),
        ]:
            ids = d["biological_residues"]
            keep = (ids >= lo) & (ids <= hi)
            if not keep.any():
                continue
            for state in ("beta", "helix"):
                series = np.isin(d["codes"][:, keep], STATE_CODES[state]).mean(1) * 100
                stats, _ = block_sem(np.arange(len(series)) * DT, series, 100, 400)
                rows.append(dict(system=k, domain=name, state=state, **stats))
    pd.DataFrame(rows).to_csv(OUT / "data/secondary_structure/domains.csv", index=False)
