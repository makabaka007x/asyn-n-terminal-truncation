#!/usr/bin/env python3
"""Prepare exact fractions, topology-mass Rg, aligned DCCM and window tables."""

import json
import warnings

import MDAnalysis as mda
import numpy as np
import pandas as pd

from aa01_system_setup.constructs import (
    AA1,
    FIRST,
    LAST,
    METRICS,
    OUT,
    ROOT,
    STATE_CODES,
    SYSTEMS,
    TIME,
    WINDOWS,
    mkdirs,
    source_paths,
)

warnings.filterwarnings("ignore", message="Element information is missing")


def lcpo(folder, group):
    table = np.loadtxt(folder / f"sasa_{group}_cpptraj_timeseries.dat")
    np.testing.assert_array_equal(table[:, 0], np.arange(1, LAST + 2))
    assert np.isfinite(table[:, 1]).all()
    return table[:, 1]


def exact_ss(paths, system):
    rawpath = paths["metrics"] / "ss_by_residue.dat"
    with rawpath.open() as handle:
        labels = handle.readline().split()[1:]
    raw = np.loadtxt(rawpath, dtype=str, comments="#")
    if not np.array_equal(raw[:, 0].astype(int), np.arange(1, LAST + 2)):
        raise ValueError("Secondary-structure frame indices are inconsistent")
    codes = raw[:, 1:].astype("U1")
    residues = np.array(
        [int(label.rsplit(":", 1)[1]) + system["start"] - 2 for label in labels]
    )
    names = [label.rsplit(":", 1)[0] for label in labels]
    if not np.array_equal(residues, np.arange(system["start"], 141)):
        raise ValueError("Incorrect cap-aware secondary-structure residue mapping")
    allowed = {code for values in STATE_CODES.values() for code in values}
    if not set(np.unique(codes)) <= allowed:
        raise ValueError(
            f"Unknown secondary-structure code: {set(np.unique(codes)) - allowed}"
        )
    indicator = {name: np.isin(codes, values) for name, values in STATE_CODES.items()}
    if not np.all(sum(indicator.values()) == 1):
        raise ValueError("Secondary-structure states are not an exact partition")
    out = {
        f"{name}_fraction": values.mean(axis=1) for name, values in indicator.items()
    }
    out["unstructured_fraction"] = (
        out["coil_fraction"] + out["turn_fraction"] + out["bend_fraction"]
    )
    nac = (residues >= 61) & (residues <= 95)
    if int(nac.sum()) != 35:
        raise ValueError("NAC must contain 35 residues")
    out["nac_beta_fraction"] = indicator["beta"][:, nac].mean(axis=1)
    np.savez_compressed(
        OUT / "data/secondary_structure" / f"{system['key']}_assignments_0-400ns.npz",
        codes=codes,
        biological_residues=residues,
        residue_names=np.array(names),
    )
    rows = []
    composition = []
    for window, mask in WINDOWS.items():
        for index, residue in enumerate(residues):
            row = dict(
                system=system["key"],
                window=window,
                residue=int(residue),
                residue_name=names[index],
                n_frames=int(mask.sum()),
            )
            row.update(
                {
                    name: float(values[mask, index].mean())
                    for name, values in indicator.items()
                }
            )
            row["unstructured"] = row["coil"] + row["turn"] + row["bend"]
            rows.append(row)
        for state in STATE_CODES:
            composition.append(
                dict(
                    system=system["key"],
                    window=window,
                    state=state,
                    fraction=float(out[f"{state}_fraction"][mask].mean()),
                    sd=float(out[f"{state}_fraction"][mask].std(ddof=1)),
                    n_frames=int(mask.sum()),
                )
            )
    return out, rows, composition


def coords_and_rg(paths, system, reference):
    universe = mda.Universe(str(paths["pdb"]), str(paths["xtc"]))
    atoms = universe.atoms
    reference_atoms = pd.read_csv(paths["masses"])
    for col, observed in [
        ("atom_index", atoms.indices + 1),
        ("resid", atoms.resids),
        ("name", atoms.names),
        ("resname", atoms.resnames),
    ]:
        np.testing.assert_array_equal(observed, reference_atoms[col].values)
    weights = reference_atoms["mass_Da"].to_numpy(dtype=float)
    core_indices = np.flatnonzero((atoms.resids >= 41) & (atoms.resids <= 140))
    ca = universe.select_atoms("name CA and resid 1:140")
    ca_residues = ca.resids.astype(int)
    if not np.array_equal(ca_residues, np.arange(system["start"], 141)):
        raise ValueError("C-alpha biological numbering is inconsistent")
    core_ca = (ca_residues >= 41) & (ca_residues <= 140)
    if core_ca.sum() != 100:
        raise ValueError("The shared fit group must contain 100 C-alpha atoms")
    centered_reference = reference - reference.mean(axis=0)
    reference_mean = reference.mean(axis=0)
    rg_whole = np.empty(len(TIME))
    rg_core = np.empty(len(TIME))
    ca_aligned = np.empty((WINDOWS["100-400ns"].sum(), len(ca), 3), dtype=np.float64)
    if len(universe.trajectory) != len(TIME):
        raise ValueError("AA frame count differs from ASYN_AA_PS")
    times = np.empty(len(TIME))
    output_frame = 0
    for trajectory in universe.trajectory:
        f = trajectory.frame
        times[f] = trajectory.time / 1000
        xyz = atoms.positions.astype(np.float64)
        center = np.average(xyz, axis=0, weights=weights)
        rg_whole[f] = np.sqrt(
            np.average(np.sum((xyz - center) ** 2, axis=1), weights=weights)
        )
        common = xyz[core_indices]
        common_weights = weights[core_indices]
        center = np.average(common, axis=0, weights=common_weights)
        rg_core[f] = np.sqrt(
            np.average(np.sum((common - center) ** 2, axis=1), weights=common_weights)
        )
        if WINDOWS["100-400ns"][f]:
            coords = ca.positions.astype(np.float64)
            moving = coords[core_ca]
            moving_mean = moving.mean(axis=0)
            left, _, right = np.linalg.svd(
                (moving - moving_mean).T @ centered_reference
            )
            correction = np.eye(3)
            correction[-1, -1] = np.linalg.det(left @ right)
            rotation = left @ correction @ right
            if not np.isclose(np.linalg.det(rotation), 1, atol=1e-8):
                raise ValueError("Invalid fit rotation")
            ca_aligned[output_frame] = (
                coords - moving_mean
            ) @ rotation + reference_mean
            output_frame += 1
    if not np.allclose(times, TIME, atol=0.001, rtol=0):
        raise ValueError("XTC time axis is not the full 0-400 ns trajectory")
    fluctuation = ca_aligned - ca_aligned.mean(axis=0)
    covariance = np.einsum(
        "fik,fjk->ij", fluctuation, fluctuation, optimize=True
    ) / len(fluctuation)
    norm = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
    correlation = np.clip(covariance / norm, -1, 1)
    if not np.allclose(correlation, correlation.T) or not np.allclose(
        np.diag(correlation), 1
    ):
        raise ValueError("DCCM is not symmetric with unit diagonal")
    pd.DataFrame(correlation, index=ca_residues, columns=ca_residues).to_csv(
        OUT / "data/matrices" / f"dccm_{system['key']}_100-400ns.csv",
        index_label="residue",
    )
    return rg_whole, rg_core, ca_residues, atoms


def main():
    mkdirs()
    METRICS.pop("rmsd_A", None)
    wt_paths = source_paths(SYSTEMS[0])
    wt = mda.Universe(str(wt_paths["pdb"]), str(wt_paths["xtc"]))
    wt.trajectory[FIRST]
    reference = (
        wt.select_atoms("name CA and resid 41:140").positions.astype(float).copy()
    )
    all_profiles, all_composition, summary, residue_rows, checks, sources = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for system in SYSTEMS:
        key = system["key"]
        print(
            f"{key}: exact DSSP fractions, topology masses, common Rg, and aligned DCCM",
            flush=True,
        )
        paths = source_paths(system)
        ss, profiles, composition = exact_ss(paths, system)
        full_rg, common_rg, ca_residues, atoms = coords_and_rg(paths, system, reference)
        table = pd.DataFrame(
            dict(
                frame=np.arange(1, LAST + 2),
                time_ns=TIME,
                rg_whole_A=full_rg,
                rg_common_A=common_rg,
                sasa_whole_A2=lcpo(paths["metrics"], "protein"),
                sasa_nac_A2=lcpo(paths["metrics"], "nac"),
                **ss,
            )
        )
        table.to_csv(OUT / "data/core" / f"{key}_per_frame_0-400ns.csv", index=False)
        for window, mask in WINDOWS.items():
            for metric in list(METRICS) + [
                "coil_fraction",
                "turn_fraction",
                "bend_fraction",
            ]:
                values = table.loc[mask, metric].to_numpy()
                units = METRICS[metric][1] if metric in METRICS else "%"
                if metric.endswith("_fraction"):
                    values = values * 100
                summary.append(
                    dict(
                        system=key,
                        window=window,
                        metric=metric,
                        units=units,
                        n_frames=len(values),
                        mean=values.mean(),
                        sd_across_frames=values.std(ddof=1),
                        median=np.median(values),
                        q05=np.quantile(values, 0.05),
                        q95=np.quantile(values, 0.95),
                    )
                )
        amino = atoms.residues[1:]
        for residue in amino:
            residue_rows.append(
                dict(
                    system=key,
                    residue=int(residue.resid),
                    name=residue.resname,
                    one_letter=AA1[residue.resname],
                    n_atoms=len(residue.atoms),
                )
            )
        all_profiles.extend(profiles)
        all_composition.extend(composition)
        checks.append(
            dict(
                system=key,
                n_frames=len(table),
                n_main=int(WINDOWS["100-400ns"].sum()),
                n_early=int(WINDOWS["100-250ns"].sum()),
                n_late=int(WINDOWS["250-400ns"].sum()),
                n_ca=len(ca_residues),
                n_nac=35,
                n_common=100,
                topology_atom_order_matched=True,
                ss_partition_exact=True,
                dccm_symmetric=True,
            )
        )
        sources.append(
            dict(
                system=key,
                paths={k: str(v.relative_to(ROOT)) for k, v in paths.items()},
                fixed_state="replica_00",
                temperature_K=300,
                whole_rg_group="protein plus six ACE cap atoms, matching the prior GROMACS Protein group",
                sasa_method="CPPTRAJ LCPO for both whole-chain and NAC; reuse full per-frame outputs",
                biological_residue_start=system["start"],
            )
        )
    pd.DataFrame(all_profiles).to_csv(
        OUT / "data/secondary_structure/residue_propensities_by_window.csv", index=False
    )
    pd.DataFrame(all_composition).to_csv(
        OUT / "data/secondary_structure/composition_by_window.csv", index=False
    )
    pd.DataFrame(residue_rows).to_csv(OUT / "data/residue_mapping.csv", index=False)
    summaries = pd.DataFrame(summary)
    summaries.to_csv(OUT / "data/core/window_summary.csv", index=False)
    comparison = []
    for (window, metric), group in summaries.groupby(["window", "metric"], sort=False):
        wt_mean = group.loc[group.system == "1-140", "mean"].iloc[0]
        for row in group.loc[group.system != "1-140"].to_dict("records"):
            difference = row["mean"] - wt_mean
            comparison.append(
                dict(
                    system=row["system"],
                    window=window,
                    metric=metric,
                    units=row["units"],
                    wt_mean=wt_mean,
                    construct_mean=row["mean"],
                    delta_vs_wt=difference,
                    direction="higher"
                    if difference > 0
                    else ("lower" if difference < 0 else "equal"),
                )
            )
    comparisons = pd.DataFrame(comparison)
    comparisons.to_csv(OUT / "data/core/comparison_vs_WT_by_window.csv", index=False)
    stability = []
    for (system, metric), group in comparisons.groupby(
        ["system", "metric"], sort=False
    ):
        values = group.set_index("window")
        row = dict(system=system, metric=metric, units=group.units.iloc[0])
        for window in ["100-400ns", "100-250ns", "250-400ns"]:
            row[f"delta_{window}"] = values.loc[window, "delta_vs_wt"]
        row["same_direction_across_late_windows"] = np.sign(
            row["delta_100-250ns"]
        ) == np.sign(row["delta_250-400ns"])
        stability.append(row)
    pd.DataFrame(stability).to_csv(
        OUT / "data/core/window_direction_stability.csv", index=False
    )
    wt_dccm = pd.read_csv(OUT / "data/matrices/dccm_1-140_100-400ns.csv", index_col=0)
    common = list(range(41, 141))
    for system in SYSTEMS[1:]:
        dccm = pd.read_csv(
            OUT / f"data/matrices/dccm_{system['key']}_100-400ns.csv", index_col=0
        )
        difference = (
            dccm.loc[common, list(map(str, common))].to_numpy()
            - wt_dccm.loc[common, list(map(str, common))].to_numpy()
        )
        pd.DataFrame(difference, index=common, columns=common).to_csv(
            OUT
            / f"data/matrices/dccm_delta_{system['key']}_minus_WT_common41-140_100-400ns.csv",
            index_label="residue",
        )
        if system["start"] != 41:
            matched = list(range(system["start"], 141))
            full_difference = (
                dccm.loc[matched, list(map(str, matched))].to_numpy()
                - wt_dccm.loc[matched, list(map(str, matched))].to_numpy()
            )
            pd.DataFrame(full_difference, index=matched, columns=matched).to_csv(
                OUT
                / f"data/matrices/dccm_delta_{system['key']}_minus_WT_common{system['start']}-140_100-400ns.csv",
                index_label="residue",
            )
    (OUT / "data/source_manifest.json").write_text(
        json.dumps(sources, ensure_ascii=False, indent=2)
    )
    (OUT / "qa/core_data_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2)
    )
    print(
        "Core data, exact secondary structure, DCCM and window tables completed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
