"""Regional densities, plateau checks and pressure anisotropy in fixed slabs."""

import argparse
import csv
import gzip
import json
from collections import deque

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from cg08_model_assembly.trajectory import (
    BOX,
    NS,
    frames,
    neighbors,
    openabc_centered_z,
    whole,
)
from cg08_model_assembly.trajectory import chain as load_chain
from settings import DATA, NAMES, OUTPUT

MOLAR = 1e27 / 6.02214076e23
FIRST, LAST, BLOCK_STEPS = 500 * NS, 3000 * NS, 500 * NS
FRAME = NS
BLOCKS = 5
BLOCK_NUMBERS = np.arange(1, BLOCKS + 1)


def read_pressure(directory, first, last):
    result = {}
    with gzip.open(directory / "pressure.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            step = int(row["step"])
            if first < step <= last:
                xx, yy, zz, lz = [
                    float(row[k]) for k in ("Pxx_bar", "Pyy_bar", "Pzz_bar", "Lz_nm")
                ]
                result[step] = 0.05 * lz * (zz - 0.5 * (xx + yy))
    return result


def centered(x, box, mass):
    chain = whole(x.reshape(100, -1, 3), box)
    com = np.average(chain, axis=1, weights=mass)
    mean = np.mean(np.exp(2j * np.pi * com[:, 2] / box[2]))
    shift = np.angle(mean) * box[2] / (2 * np.pi) if abs(mean) >= 0.2 else 0
    z = (com[:, 2] - shift + box[2] / 2) % box[2] - box[2] / 2
    return chain, z, abs(mean)


def spans_lateral_axes(coordinates, box):
    chains = whole(coordinates.reshape(100, -1, 3), box)
    points = chains.reshape(-1, 3)
    pairs, first, second = neighbors(chains, box)
    cross = first != second
    pairs, first, second = pairs[cross], first[cross], second[cross]
    images = -np.rint((points[pairs[:, 1]] - points[pairs[:, 0]]) / box).astype(int)
    edges = np.unique(np.column_stack((first, second, images)), axis=0)
    adjacency = [[] for _ in chains]
    for a, b, *image in edges:
        offset = np.array(image)
        adjacency[a].append((b, offset))
        adjacency[b].append((a, -offset))
    visited = {}
    for start in range(len(chains)):
        if start in visited:
            continue
        winding = np.zeros(3, dtype=bool)
        visited[start] = np.zeros(3, dtype=int)
        queue = deque([start])
        while queue:
            a = queue.popleft()
            for b, offset in adjacency[a]:
                image = visited[a] + offset
                if b in visited:
                    winding |= image != visited[b]
                else:
                    visited[b] = image
                    queue.append(b)
        if winding[0] and winding[1] and not winding[2]:
            return True
    return False


def density(z, dilute, span, half, width):
    return dilute + 0.5 * span * (
        np.tanh((z + half) / width) - np.tanh((z - half) / width)
    )


def fitted_regions(z, y):
    spacing = z[1] - z[0]
    span = y.max() - y.min()
    if span <= 0:
        return None
    try:
        p, _ = curve_fit(
            density,
            z,
            y,
            p0=(max(0, np.percentile(y, 10)), span, z.max() / 4, 1.5),
            bounds=(
                [0, 0, 3 * spacing, 0.2],
                [y.max(), 2 * y.max(), z.max() - 3 * spacing, z.max() / 4],
            ),
        )
    except (RuntimeError, ValueError):
        return None
    lo, delta, half, width = p
    pred = density(z, *p)
    if delta < 0.3 * y.max() or np.sum((y - pred) ** 2) > 0.35 * np.sum(
        (y - y.mean()) ** 2
    ):
        return None
    dense = np.abs(z) <= half - 1.1 * width
    dilute = np.abs(z) >= half + 1.1 * width
    return dilute, dense, half - 1.1 * width, half + 1.1 * width, 2 * half


def plateau(z, y):
    regions = fitted_regions(z, y)
    if regions is None:
        return None
    dilute, dense, inner, outer, thickness = regions
    if min(dense.sum(), dilute.sum()) < 3:
        return None
    return y[dilute].mean(), y[dense].mean(), inner, outer, thickness


def analyze(name, out, temperature):
    directory = DATA / "cg/slab" / name / f"{temperature}K"
    _, mass = load_chain(name)
    box = BOX
    edges = np.linspace(-box[2] / 2, box[2] / 2, int(np.ceil(box[2])) + 1)
    zc = 0.5 * (edges[1:] + edges[:-1])
    area = box[0] * box[1] * (edges[1] - edges[0])
    expected = FIRST + FRAME
    density_blocks = [[] for _ in range(BLOCKS)]
    fixed_mass = np.zeros((BLOCKS, 2))

    bead_histograms = np.zeros((BLOCKS, len(zc)))
    bead_masses = np.tile(mass, 100)
    all_z = []
    slab_checks = [[] for _ in range(BLOCKS)]
    for ns, x in frames(directory, FIRST // NS + 1, LAST // NS, box):
        step = ns * NS
        b = box
        if step != expected or not np.allclose(b, box, atol=2e-4):
            raise ValueError(f"{name}: bad frame {step}, expected {expected}")
        expected += FRAME
        chains, z, _ = centered(x, b, mass)
        index = (step - FIRST - 1) // BLOCK_STEPS
        density_blocks[index].append(np.histogram(z, edges)[0] * MOLAR / area)
        bead_z = openabc_centered_z(chains, b, mass)
        if bead_histograms is not None:
            bead_histograms[index] += np.histogram(bead_z, edges, weights=bead_masses)[
                0
            ]
        fixed_z = np.abs(bead_z)
        fixed_mass[index] += (
            bead_masses[fixed_z > 50].sum(),
            bead_masses[fixed_z < 5].sum(),
        )
        if (step - FIRST) % (100 * NS) == 0:
            slab_checks[index].append(spans_lateral_axes(x, b))
        all_z.append(z)

    assert expected == LAST + FRAME
    profiles = np.asarray([np.mean(i, axis=0) for i in density_blocks])

    fixed_volumes = box[0] * box[1] * np.array([box[2] - 100, 10])
    fixed = np.full_like(fixed_mass, np.nan)
    np.divide(
        fixed_mass * MOLAR / 1000 / (BLOCK_STEPS // FRAME),
        fixed_volumes,
        out=fixed,
        where=(fixed_volumes > 0) & (box[2] >= 10),
    )
    fits = [plateau(zc, y) for y in profiles]
    zseries = np.asarray(all_z)
    stable = False
    visits = (0, 0)
    inner = outer = None
    if all(f is not None for f in fits):
        inner = min(f[2] for f in fits)
        outer = max(f[3] for f in fits)
        state = np.zeros(100, int)
        entrants = leavers = 0
        for locations in zseries:
            zone = np.where(
                abs(locations) < inner, 1, np.where(abs(locations) > outer, -1, 0)
            )
            entrants += np.sum((state == -1) & (zone == 1))
            leavers += np.sum((state == 1) & (zone == -1))
            state = np.where(zone != 0, zone, state)
        visits = (entrants, leavers)
        conc = np.array([f[:2] for f in fits])
        stable = bool(
            min(visits) > 0
            and np.all(conc[:, 0] > 0)
            and np.ptp(conc[:, 1]) / conc[:, 1].mean() <= 0.25
            and conc[:, 0].max() / conc[:, 0].min() <= 3
        )
    else:
        conc = np.full((BLOCKS, 2), np.nan)
    lateral_fractions = [float(np.mean(block)) for block in slab_checks]
    stable = stable and min(lateral_fractions) >= 0.8
    pressure = read_pressure(directory, first=FIRST, last=LAST)
    pressure_steps = np.arange(FIRST + NS, LAST + 1, NS)
    if set(pressure_steps) != pressure.keys():
        raise ValueError(
            f"{name}: incomplete directional pressure samples in the analysis window"
        )
    gamma_samples = np.array([pressure[step] for step in pressure_steps])
    gamma = gamma_samples.reshape(BLOCKS, -1).mean(axis=1)
    gamma_ok = (
        stable
        and gamma.mean() > 0
        and np.all(gamma > 0)
        and np.ptp(gamma) <= gamma.mean()
    )
    profile_columns = [
        "z_nm",
        *[f"block{j}_mM" for j in BLOCK_NUMBERS],
        *[f"block{j}_mg_ml" for j in BLOCK_NUMBERS],
    ]
    np.savetxt(
        out / f"{name}_profiles.csv",
        np.column_stack([zc, profiles.T, profiles.T * mass.sum() / 1000]),
        delimiter=",",
        header=",".join(profile_columns),
        comments="",
    )
    if bead_histograms is not None:
        bead_profiles = bead_histograms * MOLAR / (1000 * area * (BLOCK_STEPS // FRAME))
        save_bead_profiles(out / f"{name}_openabc_profiles.csv", zc, bead_profiles)
    np.savetxt(
        out / f"{name}_blocks.csv",
        np.column_stack([BLOCK_NUMBERS, conc, gamma]),
        delimiter=",",
        header="block,dilute_mM,dense_mM,gamma_mN_m",
        comments="",
    )
    gamma_running = np.cumsum(gamma_samples) / np.arange(1, len(gamma_samples) + 1)
    np.savetxt(
        out / f"{name}_pressure-derived.csv",
        np.column_stack([pressure_steps, gamma_samples, gamma_running]),
        delimiter=",",
        header="step,gamma_mN_m,running_gamma_mN_m",
        comments="",
    )

    volume = float(np.prod(box))
    slab_thickness = [float(fit[4]) if fit is not None else None for fit in fits]
    meta = {
        "coexistence_sampled": stable,
        "surface_tension_stable": bool(gamma_ok),
        "box_nm": box.tolist(),
        "volume_nm3": volume,
        "overall_chain_mM": 100 * MOLAR / volume,
        "analysis_window_ns": [FIRST // NS, LAST // NS],
        "analysis_block_ns": BLOCK_STEPS // NS,
        "fitted_slab_thickness_nm_by_block": slab_thickness,
        "lateral_slab_fraction_by_block": lateral_fractions,
        "entries": int(visits[0]),
        "exits": int(visits[1]),
        "molar_mass_g_mol": float(mass.sum()),
    }
    (out / f"{name}_status.json").write_text(json.dumps(meta, indent=2) + "\n")

    return dict(
        construct=name,
        temperature_K=temperature,
        outer_mg_ml=fixed[:, 0].mean(),
        central_mg_ml=fixed[:, 1].mean(),
        outer_sem=fixed[:, 0].std(ddof=1) / np.sqrt(BLOCKS),
        central_sem=fixed[:, 1].std(ddof=1) / np.sqrt(BLOCKS),
        apparent_tension_mN_m=gamma.mean(),
        tension_block_sd=gamma.std(ddof=1),
        coexistence_sampled=stable,
    )


def save_bead_profiles(path, z, blocks):
    columns = ["z_nm", *(f"block{i}_mg_ml" for i in range(1, len(blocks) + 1))]
    np.savetxt(
        path,
        np.column_stack([z, blocks.T]),
        delimiter=",",
        header=",".join(columns),
        comments="",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("temperatures", nargs="*", type=int, metavar="K")
    temperatures = parser.parse_args().temperatures or range(290, 361, 10)
    root = OUTPUT / "phase_behavior"
    for temp in temperatures:
        if temp not in range(290, 361, 10):
            parser.error(
                "Choose a deposited temperature from 290 through 360 K in 10 K increments"
            )
        out = root / f"{temp}K"
        out.mkdir(parents=True, exist_ok=True)
        rows = [analyze(k, out, temp) for k in NAMES]
        pd.DataFrame(rows).to_csv(out / "regions.csv", index=False)
        print(temp, "K complete", flush=True)
