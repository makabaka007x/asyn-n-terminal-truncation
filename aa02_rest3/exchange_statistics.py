#!/usr/bin/env python3
"""Reconstruct continuous 400 ns REST3 walkers and summarize exchange statistics."""

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyedr

from settings import DATA, OUTPUT

OUT = DATA / "replica_exchange"
SYSTEMS = ("1-140", "7-140", "41-140")
DT_PS = 0.002
REPLEX = 1000
END_PS = 400000.0
END_STEP = 200000000
EX_HEADER = re.compile(r"^Replica exchange at step\s+(\d+)\s+time\s+([\d.eE+-]+)")
PAIR = re.compile(r"(\d+)\s+x\s+(\d+)")
SEGMENTS = ("cpu", "gpu_part0002", "gpu_part0003", "gpu_part0004")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read_events(path):
    steps, masks = [], []
    pending = None
    with path.open(errors="replace") as f:
        for line in f:
            match = EX_HEADER.match(line)
            if match:
                if pending is not None:
                    raise ValueError(f"Missing Repl ex line in {path}: {pending}")
                pending = int(match[1])
                if abs(float(match[2]) - pending * DT_PS) > 1e-5:
                    raise ValueError(f"Step/time inconsistency: {path}, {line}")
            elif pending is not None and line.startswith("Repl ex"):
                mask = 0
                for a, b in PAIR.findall(line):
                    a, b = int(a), int(b)
                    if b != a + 1 or not 0 <= a < 11:
                        raise ValueError(f"Invalid accepted pair: {line}")
                    mask |= 1 << a
                steps.append(pending)
                masks.append(mask)
                pending = None
    if pending is not None or not steps:
        raise ValueError(f"Truncated or empty exchange log: {path}")
    return np.asarray(steps, dtype=np.int64), np.asarray(masks, dtype=np.uint16)


def checkpoint(path):
    with path.open(errors="replace") as f:
        header = f.read(40000)
    m = re.search(
        r"Reading checkpoint file[^\n]*\n.*?\n\s*step:\s*(\d+)\n\s*time:\s*([\d.eE+-]+)",
        header,
        re.S,
    )
    if not m:
        raise ValueError(f"No restart checkpoint metadata in {path}")
    step, ps = int(m[1]), float(m[2])
    if abs(step * DT_PS - ps) > 1e-5:
        raise ValueError(f"Checkpoint step/time mismatch: {path}")
    return step, ps


def log_paths(root):
    return [root / "replica_00/state.log"] + [
        root / f"gpu_v01/replica_00/state_gpu.part{p:04d}.log" for p in (2, 3, 4)
    ]


def reconstruct(root, expected_handoff):
    paths = log_paths(root)
    bounds = [(0, 0.0)] + [checkpoint(p) for p in paths[1:]]
    if abs(bounds[1][1] - expected_handoff) > 1e-5:
        raise ValueError("CPU/GPU handoff differs from source audit")
    records = {}
    audit = []
    for i, path in enumerate(paths):
        steps, masks = read_events(path)
        lower = bounds[i][0]
        upper = bounds[i + 1][0] if i < 3 else END_STEP
        keep = (steps >= lower) & (steps <= upper)
        audit.append(
            {
                "segment": SEGMENTS[i],
                "log": str(path.relative_to(OUT)),
                "restart_step": int(lower),
                "restart_ps": bounds[i][1],
                "canonical_end_step": int(upper),
                "raw_events": len(steps),
                "discarded_branch_events": int((~keep).sum()),
                "first_retained_step": int(steps[keep][0]),
                "last_retained_step": int(steps[keep][-1]),
            }
        )
        for step, mask in zip(steps[keep], masks[keep]):
            # A later restart segment owns any shared boundary event.
            records[int(step)] = int(mask)
    steps = np.asarray(sorted(records), dtype=np.int64)
    expected = np.arange(REPLEX, END_STEP, REPLEX, dtype=np.int64)
    if not np.array_equal(steps, expected):
        missing = np.setdiff1d(expected, steps)[:15].tolist()
        raise ValueError(
            f"Canonical exchange schedule has gaps/extras: missing {missing}"
        )
    masks = np.asarray([records[int(s)] for s in steps], dtype=np.uint16)
    maps = np.empty((len(steps) + 1, 12), dtype=np.uint8)
    maps[0] = np.arange(12)
    pairs = np.arange(11)
    attempts = np.zeros(11, dtype=np.int64)
    accepted = np.zeros(11, dtype=np.int64)
    attempted_masks = np.empty(len(steps), dtype=np.uint16)
    for k, (step, mask) in enumerate(zip(steps, masks)):
        parity = 0 if (step // REPLEX) % 2 else 1
        attempted = pairs[parity::2]
        am = sum(1 << int(a) for a in attempted)
        attempted_masks[k] = am
        if int(mask) & ~am:
            raise ValueError(f"Exchange parity mismatch at step {step}")
        attempts[attempted] += 1
        maps[k + 1] = maps[k]
        for a in attempted:
            if int(mask) & (1 << int(a)):
                accepted[a] += 1
                maps[k + 1, a], maps[k + 1, a + 1] = maps[k, a + 1], maps[k, a]
    if not np.all(np.sort(maps, axis=1) == np.arange(12)):
        raise ValueError("Walker mapping is not a permutation")
    return steps, masks, attempted_masks, maps, attempts, accepted, bounds, audit


def read_energies(root, bounds):
    values, steps_reference, segment_reference = [], None, None
    sources = []
    for state in range(12):
        arrays, labels = [], []
        for i in range(4):
            path = (
                root / f"replica_{state:02d}/state.edr"
                if i == 0
                else root / f"gpu_v01/replica_{state:02d}/state_gpu.part{i + 1:04d}.edr"
            )
            data = pyedr.edr_to_dict(str(path))
            units = pyedr.get_unit_dictionary(str(path))
            if units.get("Time") != "ps" or units.get("Potential") != "kJ/mol":
                raise ValueError(f"Unexpected EDR units: {path}, {units}")
            time = np.asarray(data["Time"], dtype=float)
            energy = np.asarray(data["Potential"], dtype=float)
            st = np.rint(time / DT_PS).astype(np.int64)
            if not np.allclose(st * DT_PS, time, rtol=0, atol=1e-5):
                raise ValueError(f"EDR times off the integration grid: {path}")
            upper = bounds[i + 1][0] if i < 3 else END_STEP
            keep = (st >= bounds[i][0]) & (st <= upper)
            if not np.all(np.isfinite(energy)):
                raise ValueError(f"Non-finite potential in {path}")
            arrays.append(np.column_stack((st[keep], energy[keep])))
            labels.extend([i] * int(keep.sum()))
            sources.append(
                {
                    "state": state + 1,
                    "segment": SEGMENTS[i],
                    "file": str(path.relative_to(OUT)),
                    "raw_frames": len(st),
                    "retained_before_dedup": int(keep.sum()),
                    "raw_start_ps": float(time[0]),
                    "raw_end_ps": float(time[-1]),
                }
            )
        a = np.concatenate(arrays)
        labels = np.asarray(labels, dtype=np.uint8)
        order = np.argsort(a[:, 0], kind="stable")
        a, labels = a[order], labels[order]
        # Keep the later segment if both write an energy at the same checkpoint.
        unique = np.r_[np.diff(a[:, 0]) != 0, True]
        a, labels = a[unique], labels[unique]
        st = a[:, 0].astype(np.int64)
        regular = np.arange(0, END_STEP + 1, 20000, dtype=np.int64)
        if not np.all(np.isin(regular, st)):
            raise ValueError(f"Missing regular 40 ps EDR frames in state {state + 1}")
        if steps_reference is None:
            steps_reference, segment_reference = st, labels
        elif not np.array_equal(st, steps_reference) or not np.array_equal(
            labels, segment_reference
        ):
            raise ValueError("EDR states are not synchronized")
        values.append(a[:, 1])
    return steps_reference, np.column_stack(values), segment_reference, sources


def occupancy(steps, maps):
    edges = np.r_[0.0, steps * DT_PS / 1000.0, 400.0]
    weights = np.diff(edges)
    bins = np.floor((edges[:-1] + edges[1:]) / 2).astype(int)
    if not np.all(weights > 0) or not np.all((bins >= 0) & (bins < 400)):
        raise ValueError("Invalid occupancy intervals")
    # Exchanges fall on 1 ns window boundaries or inside a single window.
    if not np.all(np.floor(edges[:-1] + 1e-9) == np.floor(edges[1:] - 1e-9)):
        raise ValueError("An occupancy interval straddles a 1 ns window")
    cube = np.empty((400, 12, 12), dtype=float)  # window, state, walker
    for state in range(12):
        cube[:, state, :] = np.bincount(
            bins * 12 + maps[:, state],
            weights=weights,
            minlength=400 * 12,
        ).reshape(400, 12)
    error = float(np.max(np.abs(cube.sum(axis=2) - 1.0)))
    if error > 1e-9:
        raise ValueError(f"Occupancy does not sum to 100%: {error}")
    return cube, edges, weights, error


def mixing(maps, weights):
    inverse = np.argsort(maps, axis=1)
    rows = []
    for walker in range(12):
        seq = inverse[:, walker]
        endpoints = seq[(seq == 0) | (seq == 11)]
        anchor, crossed, trips = None, False, 0
        for state in endpoints:
            state = int(state)
            if anchor is None:
                anchor = state
            elif not crossed and state != anchor:
                crossed = True
            elif crossed and state == anchor:
                trips += 1
                crossed = False
        starts = np.r_[0, np.flatnonzero(np.diff(seq) != 0) + 1]
        residence = np.add.reduceat(weights, starts)
        rows.append(
            {
                "walker": walker + 1,
                "states_visited": len(np.unique(seq)),
                "round_trips": trips,
                "longest_state_residence_ns": float(residence.max()),
                "physical_state_fraction": float(weights[seq == 0].sum() / 400),
            }
        )
    return pd.DataFrame(rows)


def analyze(system, manifest):
    print(f"{system}: validating sources and canonical exchange chain", flush=True)
    entry = manifest["systems"][system]
    for row in entry["files"]:
        p = OUT / row["local_path"]
        if p.stat().st_size != row["bytes"] or digest(p) != row["sha256"]:
            raise ValueError(f"Raw source changed: {p}")
    root = OUT / "raw" / system
    steps, masks, amasks, maps, attempts, accepted, bounds, audit = reconstruct(
        root, entry["cpu_gpu_handoff_ps"]
    )
    data_out = OUTPUT / "replica_exchange" / system
    data_out.mkdir(parents=True, exist_ok=True)
    e_steps, energy, e_segments, edr_audit = read_energies(root, bounds)
    # GROMACS writes EDR before attempting exchange at that same integration step.
    indices = np.searchsorted(steps, e_steps, side="left")
    energy_map = maps[indices]
    walker_energy = np.take_along_axis(energy, np.argsort(energy_map, axis=1), axis=1)
    conserved = np.array_equal(np.sort(energy.ravel()), np.sort(walker_energy.ravel()))
    if not conserved:
        raise ValueError("Walker reassignment changed the energy sample multiset")
    cube, edges, weights, occ_error = occupancy(steps, maps)
    rates, transition = accepted / attempts, accepted / len(steps)
    pair_table = pd.DataFrame(
        {
            "state_i": np.arange(1, 12),
            "state_j": np.arange(2, 13),
            "exchange_cycles": len(steps),
            "attempts": attempts,
            "accepted": accepted,
            "transition_probability": transition,
            "acceptance_rate": rates,
        }
    )
    pair_table.to_csv(data_out / "adjacent_pair_statistics.csv", index=False)
    # Integer columns retain 1-based external labels; mapping is after each event.
    pair_labels = {
        mask: ";".join(f"{i + 1}-{i + 2}" for i in range(11) if mask & (1 << i))
        for mask in set(map(int, masks)) | set(map(int, amasks))
    }
    events = pd.DataFrame(
        {
            "step": steps,
            "time_ns": steps * DT_PS / 1000,
            "attempted_pairs": [pair_labels[int(m)] for m in amasks],
            "accepted_pairs": [pair_labels[int(m)] for m in masks],
        }
    )
    for s in range(12):
        events[f"walker_at_state_{s + 1:02d}_after_exchange"] = maps[1:, s] + 1
    events.to_csv(data_out / "exchange_events.csv.gz", index=False, compression="gzip")
    n = len(e_steps)
    pd.DataFrame(
        {
            "step": np.repeat(e_steps, 12),
            "time_ns": np.repeat(e_steps * DT_PS / 1000, 12),
            "lambda_state": np.tile(np.arange(1, 13), n),
            "walker_before_exchange": energy_map.ravel() + 1,
            "potential_kJ_mol": energy.ravel(),
            "segment": np.repeat(np.asarray(SEGMENTS)[e_segments], 12),
        }
    ).to_csv(
        data_out / "potential_by_state_and_walker.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(
        {
            "window_start_ns": np.repeat(np.arange(400), 144),
            "window_end_ns": np.repeat(np.arange(1, 401), 144),
            "lambda_state": np.tile(np.repeat(np.arange(1, 13), 12), 400),
            "walker": np.tile(np.arange(1, 13), 400 * 12),
            "occupancy_fraction": cube.ravel(),
        }
    ).to_csv(data_out / "occupancy_1ns.csv.gz", index=False, compression="gzip")
    mix = mixing(maps, weights)
    mix.to_csv(data_out / "walker_mixing.csv", index=False)
    ladder_text = (root / "rest3_ladder.tsv").read_text().replace("\\t", "\t")
    ladder = pd.read_csv(io.StringIO(ladder_text), sep="\t")
    if len(ladder) != 12:
        raise ValueError("Ladder does not contain 12 states")
    ladder.insert(0, "lambda_state", np.arange(1, 13))
    ladder.to_csv(data_out / "lambda_ladder.csv", index=False)
    return {
        "system": system,
        "exchange_events": len(steps),
        "edr_frames_per_state": n,
        "mean_transition_probability": float(transition.mean()),
        "mean_acceptance_rate": float(rates.mean()),
        "minimum_acceptance_rate": float(rates.min()),
        "bottleneck_pair": f"{int(rates.argmin()) + 1}-{int(rates.argmin()) + 2}",
        "minimum_states_visited": int(mix.states_visited.min()),
        "total_round_trips": int(mix.round_trips.sum()),
    }


def verify_small_mapping_case():
    # One accepted swap at the energy-output step must not reassign that frame.
    event_steps = np.array([1000, 2000])
    maps = np.array([[0, 1], [1, 0], [1, 0]])
    sample_steps = np.array([0, 1000, 1001, 2000])
    assert np.array_equal(
        maps[np.searchsorted(event_steps, sample_steps, side="left")],
        [[0, 1], [0, 1], [1, 0], [1, 0]],
    )


if __name__ == "__main__":
    verify_small_mapping_case()
    sources = json.loads((Path(__file__).with_name("source_manifest.json")).read_text())
    rows = [analyze(k, sources) for k in SYSTEMS]
    pd.DataFrame(rows).to_csv(OUTPUT / "replica_exchange/summary.csv", index=False)
