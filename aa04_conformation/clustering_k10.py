#!/usr/bin/env python3
"""Apply the JCTC 2023 RMSD/t-SNE/k-means workflow to three full-chain ensembles."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis.lib.qcprot import CalcRMSDRotationalMatrix
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

from aa01_system_setup.constructs import DT, DT_PS, FIRST, LAST, NFRAMES
from settings import DATA as PROJECT
from settings import OUTPUT

CLUSTER = OUTPUT / "cluster"
TAG = "backbone_rmsd"
METHOD = CLUSTER / "intermediates" / TAG
REPORT = CLUSTER / "reports" / TAG

PERPLEXITY = 400 if DT_PS == 40 else 100


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def status(system, stage, **kwargs):
    value = dict(
        system=system, stage=stage, updated=time.strftime("%Y-%m-%d %H:%M:%S"), **kwargs
    )
    write_json(REPORT / f"{system}_status.json", value)
    print(json.dumps(value), flush=True)


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest())


def load_coordinates(system):
    folder = METHOD / system
    folder.mkdir(parents=True, exist_ok=True)
    sources = json.loads((OUTPUT / "basic/data/source_manifest.json").read_text())
    spec = next(item for item in sources if item["system"] == system)
    pdb, xtc = (PROJECT / spec["paths"][key] for key in ("pdb", "xtc"))
    source = dict(pdb=fingerprint(pdb), xtc=fingerprint(xtc))
    cache = folder / "coordinates.npz"
    manifest_path = folder / "coordinate_manifest.json"
    if cache.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["source"] != source:
            raise ValueError("Choose a fresh ASYN_OUTPUT for changed inputs")
        if manifest["source"] == source:
            with np.load(cache) as data:
                return {key: data[key] for key in data.files}, manifest
    u = mda.Universe(str(pdb), str(xtc))
    start = int(spec["biological_residue_start"])
    residues = u.select_atoms(f"name CA and resid {start}:140").residues
    ca = u.select_atoms(f"name CA and resid {start}:140")
    bb = u.select_atoms(f"name N CA C and resid {start}:140")
    n_res = 141 - start
    assert len(ca) == n_res and len(bb) == 3 * n_res
    assert np.array_equal(ca.resids, np.arange(start, 141))
    assert set(bb.resnames).isdisjoint({"ACE", "NME"})
    for residue in residues:
        assert sorted(residue.atoms.select_atoms("name N CA C").names) == [
            "C",
            "CA",
            "N",
        ]
    n = NFRAMES
    backbone = np.empty((n, len(bb), 3), dtype=np.float32)
    ca_xyz = np.empty((n, n_res, 3), dtype=np.float32)
    times = np.empty(n)
    frame_ids = np.arange(FIRST, LAST + 1)
    assert len(u.trajectory) == LAST + 1
    for row, frame in enumerate(frame_ids):
        ts = u.trajectory[int(frame)]
        backbone[row] = bb.positions
        ca_xyz[row] = ca.positions
        times[row] = ts.time / 1000
    assert np.allclose(times, 100 + np.arange(n) * DT, atol=1e-5)
    assert np.isfinite(backbone).all() and np.isfinite(ca_xyz).all()
    # Map each displayed C-alpha into the exact selected backbone atom ordering.
    bb_position = {int(index): i for i, index in enumerate(bb.indices)}
    ca_in_bb = np.array([bb_position[int(index)] for index in ca.indices])
    result = dict(
        backbone=backbone,
        ca=ca_xyz,
        time_ns=times,
        frame_id=frame_ids,
        residue_id=ca.resids.copy(),
        ca_in_backbone=ca_in_bb,
    )
    np.savez(cache, **result)
    manifest = dict(
        system=system,
        source=source,
        n_frames=n,
        n_residues=n_res,
        backbone_atoms=len(bb),
        atom_names=["N", "CA", "C"],
        backbone_atom_names=bb.names.tolist(),
        backbone_atom_resids=bb.resids.tolist(),
        units="Angstrom",
        first_frame=FIRST,
        last_frame=LAST,
        first_time_ns=100.0,
        last_time_ns=400.0,
        cap_atoms_included=False,
    )
    write_json(manifest_path, manifest)
    return result, manifest


def pairwise_rmsd(system, coordinates):
    folder = METHOD / system
    path = folder / "backbone_pairwise_rmsd_A.npy"
    n, atoms, _ = coordinates.shape
    if path.exists():
        result = np.load(path, mmap_mode="r")
        assert result.shape == (n, n) and result.dtype == np.float32
        return result
    x = np.asarray(coordinates, dtype=np.float64)
    x -= x.mean(axis=1, keepdims=True)
    norms = np.einsum("nai,nai->n", x, x)
    temp = path.with_name("backbone_pairwise_rmsd_A.tmp.npy")
    result = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(n, n))
    begin = time.perf_counter()
    for lo in range(0, n, 48):
        hi = min(n, lo + 48)
        # Compute only blocks on/above the diagonal. Proper rotation excludes reflection.
        cov = np.einsum("bka,nkc->bnac", x[lo:hi], x[lo:], optimize=True)
        flat = cov.reshape(-1, 3, 3)
        singular = np.linalg.svd(flat, compute_uv=False)
        trace = singular.sum(axis=1) - 2 * singular[:, -1] * (np.linalg.det(flat) < 0)
        d2 = (
            norms[lo:hi, None] + norms[None, lo:] - 2 * trace.reshape(hi - lo, n - lo)
        ) / atoms
        values = np.sqrt(np.maximum(d2, 0)).astype(np.float32)
        for offset, i in enumerate(range(lo, hi)):
            row = values[offset, i - lo :]
            result[i, i:] = row
            result[i:, i] = row
        if lo % 480 == 0:
            status(
                system,
                "pairwise_RMSD",
                completed_rows=hi,
                total_rows=n,
                elapsed_seconds=round(time.perf_counter() - begin, 1),
            )
    np.fill_diagonal(result, 0)
    result.flush()
    del result
    temp.replace(path)
    return np.load(path, mmap_mode="r")


def validate_distance(system, coordinates, distance):
    rng = np.random.default_rng(20261102)
    probes = []
    for _ in range(40):
        i, j = rng.integers(0, len(coordinates), size=2)
        a, b = np.asarray(coordinates[[i, j]], dtype=np.float64)
        a -= a.mean(axis=0)
        b -= b.mean(axis=0)
        independent = CalcRMSDRotationalMatrix(a, b, len(a), None, None)
        probes.append(
            dict(
                i=int(i),
                j=int(j),
                qcp_A=float(independent),
                cached_A=float(distance[i, j]),
                error_A=float(abs(independent - distance[i, j])),
            )
        )
    checks = dict(
        n_frames=len(distance),
        zero_diagonal=bool(np.all(np.diag(distance) == 0)),
        max_qcp_error_A=max(p["error_A"] for p in probes),
        probes=probes,
    )
    checks["max_symmetry_error_A"] = float(
        np.max(np.abs(distance[::200, :] - distance[:, ::200].T))
    )
    checks["all_finite"] = bool(np.isfinite(distance).all())
    assert checks["max_qcp_error_A"] < 2e-5
    assert (
        checks["max_symmetry_error_A"] == 0
        and checks["all_finite"]
        and checks["zero_diagonal"]
    )
    write_json(REPORT / f"{system}_distance_QA.json", checks)


def cluster_labels(embedding, k):
    raw = KMeans(
        n_clusters=k, n_init=20, random_state=0, algorithm="lloyd"
    ).fit_predict(embedding)
    counts = np.bincount(raw, minlength=k)
    rank = np.argsort(-counts, kind="stable")
    renumber = np.empty(k, dtype=int)
    renumber[rank] = np.arange(k)
    return renumber[raw]


def fit(system):
    if DT_PS == 1000:
        print(
            "1 ns demonstration with perplexity 100. Use 40 ps inputs for the study clustering."
        )
    status(system, "loading_coordinates")
    data, manifest = load_coordinates(system)
    distance = pairwise_rmsd(system, data["backbone"])
    validate_distance(system, data["backbone"], distance)
    for perp in (PERPLEXITY,):
        path = METHOD / system / f"tsne_p{perp}_seed0.npy"
        meta_path = path.with_suffix(".json")
        if path.exists() and meta_path.exists():
            embedding = np.load(path)
            meta = json.loads(meta_path.read_text())
        else:
            status(system, "tSNE", perplexity=perp)
            model = TSNE(
                n_components=2,
                perplexity=perp,
                learning_rate=200,
                max_iter=3500,
                n_iter_without_progress=3500,
                min_grad_norm=0,
                metric="precomputed",
                init="random",
                random_state=0,
                early_exaggeration=12,
                method="barnes_hut",
                angle=0.5,
                n_jobs=4,
                verbose=2,
            )
            t0 = time.perf_counter()
            embedding = model.fit_transform(np.asarray(distance).copy())
            np.save(path, embedding)
            meta = dict(
                perplexity=perp,
                seed=0,
                learning_rate=200,
                max_iter=3500,
                iteration_index_zero_based=int(model.n_iter_),
                iterations_completed=int(model.n_iter_) + 1,
                KL=float(model.kl_divergence_),
                seconds=time.perf_counter() - t0,
                n_frames=len(distance),
            )
            write_json(meta_path, meta)
        assert embedding.shape == (NFRAMES, 2) and np.isfinite(embedding).all()

        labels = cluster_labels(embedding, 10)
        target = CLUSTER / "assignments" / system
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / f"labels_p{perp}_K10.npy", labels)
        coords = data
        core = (
            pd.read_csv(
                CLUSTER.parent / "basic/data/core" / f"{system}_per_frame_0-400ns.csv"
            )
            .iloc[coords["frame_id"]]
            .reset_index(drop=True)
        )
        stats, selections = [], []
        for cluster in range(10):
            members = np.flatnonzero(labels == cluster)
            center = embedding[members].mean(axis=0)
            order = np.argsort(
                np.sum((embedding[members] - center) ** 2, axis=1), kind="stable"
            )
            chosen = members[order[:10]]
            pair = np.asarray(distance[np.ix_(members, members)])[
                np.triu_indices(len(members), 1)
            ]
            stats.append(
                dict(
                    system=system,
                    cluster=cluster + 1,
                    n_frames=len(members),
                    population_pct=100 * len(members) / NFRAMES,
                    mean_pairwise_backbone_RMSD_A=float(pair.mean())
                    if pair.size
                    else np.nan,
                    q10_pairwise_backbone_RMSD_A=float(np.quantile(pair, 0.1))
                    if pair.size
                    else np.nan,
                    q90_pairwise_backbone_RMSD_A=float(np.quantile(pair, 0.9))
                    if pair.size
                    else np.nan,
                    mean_Rg_A=float(core.rg_whole_A.iloc[members].mean()),
                    mean_beta_fraction=float(core.beta_fraction.iloc[members].mean()),
                )
            )
            for rank, index in enumerate(chosen, 1):
                assert labels[index] == cluster
                selections.append(
                    dict(
                        system=system,
                        cluster=cluster + 1,
                        rank=rank,
                        frame_index=int(index),
                        source_frame=int(coords["frame_id"][index]),
                        time_ns=float(coords["time_ns"][index]),
                        tsne_centroid_distance=float(
                            np.linalg.norm(embedding[index] - center)
                        ),
                    )
                )
        stats, selections = pd.DataFrame(stats), pd.DataFrame(selections)
        assert (
            len(selections) == sum(min(10, int(n)) for n in stats.n_frames)
            and stats.n_frames.sum() == NFRAMES
        )
        assert abs(stats.population_pct.sum() - 100) < 1e-8
        assignment = pd.DataFrame(
            dict(
                frame_index=np.arange(NFRAMES),
                source_frame=coords["frame_id"],
                time_ns=coords["time_ns"],
                cluster=labels + 1,
                tsne1=embedding[:, 0],
                tsne2=embedding[:, 1],
                rg_whole_A=core.rg_whole_A,
                beta_fraction=core.beta_fraction,
            )
        )
        assignment.to_csv(target / "frame_assignments_properties.csv", index=False)
        stats.to_csv(target / "cluster_statistics.csv", index=False)
        selections.to_csv(target / "selected_frames.csv", index=False)

        import MDAnalysis as mda

        spec = next(
            v
            for v in json.loads(
                (CLUSTER.parent / "basic/data/source_manifest.json").read_text()
            )
            if v["system"] == system
        )
        u = mda.Universe(*(str(PROJECT / spec["paths"][k]) for k in ["pdb", "xtc"]))
        for row in selections[selections["rank"] == 1].itertuples():
            u.trajectory[row.source_frame]
            dst = CLUSTER / "representatives" / system / f"C{row.cluster:02d}"
            dst.mkdir(parents=True, exist_ok=True)
            u.atoms.write(str(dst / "representative.pdb"))


if __name__ == "__main__":
    for key in ["1-140", "7-140", "41-140"]:
        fit(key)
