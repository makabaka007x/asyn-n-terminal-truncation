"""Restartable, fixed-protocol HPS-Urry simulation."""

import argparse
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
import openmm as mm
from openabc.forcefields import HPSModel
from openabc.forcefields.parsers import HPSParser
from openmm import app
from openmm import unit as u
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from settings import OUTPUT

ROOT = OUTPUT / "cg_simulation"
DT = 0.01
NS = 100_000
FRAME = 10_000
NAMES = ("1-140", "7-140", "41-140")
NPT_K = 150
WARM_NS = 150
MOLAR = 1e27 / 6.02214076e23
STAGE_SEED_OFFSET = {"npt": 0, "warm": 200, "production": 300}


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def vectors(lengths):
    return tuple(mm.Vec3(*p) for p in np.diag(lengths)) * u.nanometer


def save_topology(path, topology, positions):
    stream = io.StringIO()
    app.PDBxFile.writeFile(topology, positions * u.nanometer, stream, keepIds=True)
    atomic(path, stream.getvalue().encode())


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


def largest_cluster(xyz, box, contacts=None):
    _, a, b = neighbors(xyz, box) if contacts is None else contacts
    mask = a != b
    n, labels = connected_components(
        csr_matrix(
            (np.ones(mask.sum()), (a[mask], b[mask])), shape=(len(xyz), len(xyz))
        ),
        directed=False,
    )
    return labels == np.bincount(labels, minlength=n).argmax()


def whole(xyz, box):
    delta = np.diff(xyz, axis=1)
    delta -= box * np.rint(delta / box)
    return np.concatenate((xyz[:, :1], xyz[:, :1] + np.cumsum(delta, axis=1)), axis=1)


def make_model(source, data):
    parser = HPSParser(str(source / "monomer.pdb"))
    parser.atoms.loc[parser.atoms.index[-1], "charge"] -= 1
    histidine = parser.atoms.index[50 - data["first"]]
    if data["names"][50 - data["first"]] != "HIS":
        raise ValueError("residue 50 must map to HIS")
    parser.atoms.loc[histidine, "charge"] = 0.12
    charge = parser.atoms.charge.sum()
    if not np.isclose(charge, -11.88 if data["first"] == 41 else -9.88):
        raise ValueError(f"unexpected single-chain charge: {charge}")
    model = HPSModel()
    topology = app.Topology()
    for i in range(100):
        model.append_mol(parser)
        chain = topology.addChain(f"C{i + 1:03}")
        last = None
        for res_id, name in enumerate(data["names"], data["first"]):
            residue = topology.addResidue(name, chain, id=str(res_id))
            bead = topology.addAtom("CA", app.element.carbon, residue)
            if last is not None:
                topology.addBond(last, bead)
            last = bead
    lengths = [data["side_nm"]] * 3
    topology.setPeriodicBoxVectors(vectors(lengths))
    model.create_system(
        topology, box_a=10 * lengths[0], box_b=10 * lengths[1], box_c=10 * lengths[2]
    )
    model.add_protein_bonds()
    model.add_contacts(hydropathy_scale="Urry", epsilon=0.8368, mu=1, delta=0.08)
    model.add_dh_elec(
        ldby=1 * u.nanometer, dielectric_water=80, cutoff=3.5 * u.nanometer
    )
    assert model.system.getNumParticles() == 100 * len(data["names"])
    return (
        topology,
        mm.XmlSerializer.serialize(model.system),
        parser.atoms.mass.to_numpy(),
    )


def state_arrays(context):
    s = context.getState(getPositions=True, getVelocities=True)
    return (
        s.getPositions(asNumpy=True).value_in_unit(u.nanometer),
        s.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond),
        np.diag(s.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)),
    )


def simulation(top, xml, lengths, seed, stage, temperature=310):
    system = mm.XmlSerializer.deserialize(xml)
    system.setDefaultPeriodicBoxVectors(*vectors(lengths))
    top.setPeriodicBoxVectors(vectors(lengths))
    if stage == "npt":
        barostat = mm.MonteCarloBarostat(1 * u.bar, NPT_K * u.kelvin, 25)
        barostat.setRandomNumberSeed(seed + 1)
        system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(
        (temperature if stage == "production" else NPT_K) * u.kelvin,
        1 / u.picosecond,
        DT * u.picoseconds,
    )
    integrator.setRandomNumberSeed(seed)
    return app.Simulation(
        top,
        system,
        integrator,
        mm.Platform.getPlatformByName("CUDA"),
        {"Precision": "mixed"},
    )


class Pressure:
    columns = ("Pxx_bar", "Pyy_bar", "Pzz_bar", "Lz_nm")

    def __init__(self, sim, temperature):
        system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(sim.system))
        self.barostat = mm.MonteCarloAnisotropicBarostat(
            mm.Vec3(1, 1, 1) * u.bar, temperature * u.kelvin, True, True, True, 0
        )
        system.addForce(self.barostat)
        self.integrator = mm.VerletIntegrator(DT * u.picosecond)
        self.context = mm.Context(
            system,
            self.integrator,
            mm.Platform.getPlatformByName("CUDA"),
            {"Precision": "double"},
        )

    def sample(self, sim):
        s = sim.context.getState(getPositions=True, getVelocities=True)
        self.context.setPeriodicBoxVectors(*s.getPeriodicBoxVectors())
        self.context.setPositions(s.getPositions())
        self.context.setVelocities(s.getVelocities())
        p = self.barostat.computeCurrentPressure(self.context)
        if hasattr(p, "value_in_unit"):
            p = p.value_in_unit(u.bar)
        if not np.isfinite(list(p)).all():
            raise ValueError("nonfinite directional pressure")
        box = s.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        return [*p, box[2, 2]]


def ensure_npt_history(path, step):
    if path.exists():
        with path.open() as f:
            valid = [r for r in csv.reader(f) if r[0] == "step" or int(r[0]) <= step]
        atomic(path, ("".join(",".join(r) + "\n" for r in valid)).encode())


def advance(
    sim,
    stage,
    directory,
    target,
    temperature=310,
    stop_marker=ROOT / "STOP",
    *,
    pressure_type=Pressure,
    sample_interval=None,
    ramp_ns=WARM_NS,
):
    start = sim.currentStep
    if target <= start:
        return
    prefix = directory / f"{start:012d}-{time.time_ns()}"
    trajectory = stage == "production"
    interval = sample_interval or (FRAME if target < NS else NS)
    pressure = pressure_type(sim, temperature) if trajectory else None
    history = directory / "volume.csv"
    pressure_stage = stage == "npt"
    if pressure_stage:
        ensure_npt_history(history, start)
    if trajectory:
        atomic(
            prefix.with_suffix(".json"),
            json.dumps({"start": start, "report_every": FRAME}).encode(),
        )
        sim.reporters.append(
            app.XTCReporter(
                str(prefix.with_suffix(".xtc")), FRAME, enforcePeriodicBox=True
            )
        )
    with prefix.with_suffix(".csv").open("w", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["step", "potential_kj_mol", "volume_nm3", *pressure_type.columns]
        )
        saved = time.monotonic()
        begin = saved
        while sim.currentStep < target:
            if stop_marker is not None and stop_marker.exists():
                atomic(directory / "checkpoint.chk", sim.context.createCheckpoint())
                raise SystemExit(75)
            if stage == "warm":
                fraction = min((sim.currentStep // NS) / ramp_ns, 1)
                sim.integrator.setTemperature(
                    (NPT_K + (temperature - NPT_K) * fraction) * u.kelvin
                )
            boundary = min(target, (sim.currentStep // interval + 1) * interval)
            sim.step(boundary - sim.currentStep)
            step = sim.currentStep
            s = sim.context.getState(getEnergy=True)
            energy = s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            volume = s.getPeriodicBoxVolume().value_in_unit(u.nanometer**3)
            if not np.isfinite([energy, volume]).all():
                raise ValueError(f"nonfinite state at {stage} step {step}")
            writer.writerow(
                [step, energy, volume, *((pressure.sample(sim)) if pressure else [])]
            )
            if pressure_stage:
                box = s.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
                with history.open("a") as f:
                    if f.tell() == 0:
                        f.write("step,volume_nm3,Lz_nm\n")
                    f.write(f"{step},{volume},{box[2, 2]}\n")
            if step == target or time.monotonic() - saved >= 300:
                atomic(directory / "checkpoint.chk", sim.context.createCheckpoint())
                saved = time.monotonic()
            elapsed = time.monotonic() - begin
            if step == target or step % (10 * NS) == 0:
                print(
                    stage,
                    step,
                    f"{(step - start) * DT * 86.4 / elapsed:.2f} ns/day",
                    flush=True,
                )
    sim.reporters.clear()


def inputs(name, root=ROOT):
    source = root / "inputs" / name
    data = json.loads((source / "packed.json").read_text())
    topology, system_xml, masses = make_model(source, data)
    return topology, system_xml, masses, data


def save_state(directory, sim):
    positions, velocities, box = state_arrays(sim.context)
    output = io.BytesIO()
    np.savez(
        output,
        positions=positions,
        velocities=velocities,
        box=box,
        step=sim.currentStep,
    )
    atomic(directory / "final.npz", output.getvalue())


def load_state(path):
    with np.load(path) as state:
        return tuple(state[key] for key in ("positions", "velocities", "box"))


def extend_slab(positions, old, masses, slab_box=None):
    new = old * [1, 1, 10] if slab_box is None else np.asarray(slab_box, dtype=float)
    chains = whole(positions.reshape(100, -1, 3), old)
    centers = np.average(chains, axis=1, weights=masses)
    cluster = largest_cluster(chains, old)
    phase = np.exp(2j * np.pi * centers[cluster, 2] / old[2]).mean()
    cluster_z = np.angle(phase) * old[2] / (2 * np.pi)
    mapped = centers % old
    relative_z = (centers[:, 2] - cluster_z + old[2] / 2) % old[2] - old[2] / 2
    if slab_box is not None:
        lateral_scale = new[:2] / old[:2]
        mapped[:, :2] *= lateral_scale
        # Keep the volume used by the compressed layer during remapping.
        relative_z /= np.prod(lateral_scale)
    mapped[:, 2] = relative_z + new[2] / 2
    return (chains + (mapped - centers)[:, None]).reshape(-1, 3), new


def minimum_ok(sim):
    positions, _, box = state_arrays(sim.context)
    tree = periodic_tree(positions, box)
    return len(tree.query_pairs(0.20, output_type="ndarray")) == 0


def relax_fixed_slab(sim, positions, compressed_box, target, masses):
    start = np.array([*compressed_box[:2], target[2]])
    ratio = target[:2] / start[:2]
    increments = int(np.ceil(np.max(np.abs(np.log(ratio))) / np.log(1.01)))
    boxes = [start]
    for step in range(1, increments):
        boxes.append(np.array([*(start[:2] * ratio ** (step / increments)), target[2]]))
    boxes.append(target)
    previous = compressed_box
    for box in boxes:
        mapped, _ = extend_slab(positions, previous, masses, box)
        sim.context.setPeriodicBoxVectors(*vectors(box))
        sim.context.setPositions(mapped * u.nanometer)
        sim.minimizeEnergy(maxIterations=1000)
        if not minimum_ok(sim):
            raise ValueError(
                f"bead overlap after fixed-slab relaxation at {box.tolist()} nm"
            )
        positions, _, previous = state_arrays(sim.context)


def check_compression(sim, directory, duration):
    with (directory / "volume.csv").open() as handle:
        history = {int(row["step"]): row for row in csv.DictReader(handle)}
    values = [
        float(history[step * NS]["volume_nm3"])
        for step in range(duration - 19, duration + 1)
    ]
    old, new = np.mean(values[:10]), np.mean(values[10:])
    drift = float(abs(new - old) / old)
    positions, _, box = state_arrays(sim.context)
    cluster = int(largest_cluster(positions.reshape(100, -1, 3), box).sum())
    contact_ok = bool(minimum_ok(sim))
    ready = drift <= 0.05 and cluster >= 80
    return dict(
        duration_ns=duration,
        temperature_K=NPT_K,
        box_nm=box.tolist(),
        relative_drift=drift,
        largest_cluster=cluster,
        contact_ok=contact_ok,
        ready=ready,
    )


def run_stage(name, stage, duration, temperature=310, *, root=ROOT, slab_box=None):
    shared = root / "runs" / name
    directory = shared / stage if stage == "npt" else shared / f"{temperature}K" / stage
    directory.mkdir(parents=True, exist_ok=True)
    compression = stage == "npt"
    status = (
        directory / f"check-{duration}.json" if compression else directory / "final.npz"
    )
    if status.exists():
        if not compression:
            with np.load(status) as state:
                if int(state["step"]) != duration * NS:
                    raise ValueError(
                        f"{status} does not match the requested {duration} ns"
                    )
        return
    top, xml, masses, data = inputs(name, root)
    seed = data.get("dynamics_seed", data["seed"]) + 10_000 + STAGE_SEED_OFFSET[stage]
    if not compression:
        seed += 1000 * temperature
    if stage == "npt":
        positions = np.array(data["positions_nm"]).reshape(-1, 3)
        box = np.full(3, data["side_nm"], dtype=float)
    elif stage == "warm":
        accepted = int((root / "npt.accepted").read_text())
        with np.load(shared / "npt" / "final.npz") as state:
            if int(state["step"]) != accepted * NS:
                raise ValueError(
                    f"{name}: compressed state does not match the common {accepted} ns check"
                )
            positions, compressed_box = state["positions"], state["box"]
        if slab_box is None:
            positions, box = extend_slab(positions, compressed_box, masses)
        else:
            box = np.asarray(slab_box, dtype=float)
    else:
        positions, velocities, box = load_state(directory.parent / "warm" / "final.npz")

    sim = simulation(top, xml, box, seed, stage, temperature)
    checkpoint = directory / "checkpoint.chk"
    if checkpoint.exists():
        sim.loadCheckpoint(str(checkpoint))
        if sim.currentStep > duration * NS:
            raise ValueError(f"{name} {stage} has passed its requested checkpoint")
        if not compression:
            actual_box = (
                sim.context.getState()
                .getPeriodicBoxVectors(asNumpy=True)
                .value_in_unit(u.nanometer)
            )
            if not np.allclose(actual_box, np.diag(box)):
                raise ValueError(
                    f"{checkpoint} has a different box from the planned slab"
                )
    else:
        if stage == "warm" and slab_box is not None:
            relax_fixed_slab(sim, positions, compressed_box, box, masses)
        else:
            sim.context.setPositions(positions * u.nanometer)
            if stage != "production":
                sim.minimizeEnergy(maxIterations=1000)
                if not minimum_ok(sim):
                    raise ValueError(f"{name} {stage}: bead overlap after minimization")
        if stage in ("npt", "warm"):
            sim.context.setVelocitiesToTemperature(NPT_K * u.kelvin, seed + 2)
        else:
            sim.context.setVelocities(velocities * u.nanometer / u.picosecond)
        if stage == "warm":
            relaxed, _, _ = state_arrays(sim.context)
            save_topology(directory / "start.cif", top, relaxed)
            volume = float(np.prod(box))
            metadata = {
                "compressed_box_nm": compressed_box.tolist(),
                "slab_box_nm": box.tolist(),
                "volume_nm3": volume,
                "overall_chain_mM": 100 * MOLAR / volume,
                "npt_ns": accepted,
                "npt_temperature_K": NPT_K,
                "velocity_seed": seed + 2,
            }
            atomic(
                directory.parent / "slab-box.json",
                json.dumps(metadata, indent=2).encode(),
            )
            print(f"{name} {temperature} K slab: {metadata}", flush=True)
        if stage == "production":
            save_topology(directory.parent / "topology.cif", top, positions)
            atomic(
                directory.parent / "system.xml",
                mm.XmlSerializer.serialize(sim.system).encode(),
            )

    advance(
        sim, stage, directory, duration * NS, temperature, stop_marker=root / "STOP"
    )
    save_state(directory, sim)
    if compression:
        result = check_compression(sim, directory, duration)
        atomic(status, json.dumps(result).encode())
        print(name, stage, result, flush=True)


def smoke_test(name, compressed_fixture, npt_checkpoint=None):
    top, xml, masses, data = inputs(name)
    directory = ROOT / "smoke" / f"{name}-{time.time_ns()}"
    directory.mkdir(parents=True)
    if npt_checkpoint is not None:
        isotropic = simulation(
            top, xml, [data["side_nm"]] * 3, data["seed"] + 10_000, "npt"
        )
        isotropic.loadCheckpoint(str(npt_checkpoint))
        restored_step = isotropic.currentStep
        isotropic.step(50)
        assert isotropic.currentStep == restored_step + 50
        print(
            f"PASS: existing NPT checkpoint loaded at step {restored_step}", flush=True
        )
        del isotropic

    source_positions, _, old = load_state(compressed_fixture)
    positions, box = extend_slab(source_positions, old, masses)
    np.testing.assert_allclose(box, old * [1, 1, 10])
    native = whole(source_positions.reshape(100, -1, 3), old)
    mapped = positions.reshape(native.shape)
    np.testing.assert_allclose(
        np.diff(mapped, axis=1), np.diff(native, axis=1), atol=1e-10
    )
    assert np.isclose(np.prod(box), 10 * np.prod(old))
    seed = data["seed"] + 123
    sim = simulation(top, xml, box, seed, "warm")
    sim.context.setPositions(positions * u.nanometer)
    sim.minimizeEnergy(maxIterations=1000)
    assert minimum_ok(sim)
    sim.context.setVelocitiesToTemperature(NPT_K * u.kelvin, seed + 2)
    warm_dir = directory / "warm"
    warm_dir.mkdir()
    advance(sim, "warm", warm_dir, 1000, stop_marker=None)
    positions, velocities, warmed_box = state_arrays(sim.context)
    np.testing.assert_allclose(warmed_box, box)
    del sim

    sim = simulation(top, xml, box, seed, "production")
    cif = directory / "topology.cif"
    save_topology(cif, top, positions)
    restored = app.PDBxFile(str(cif)).topology
    assert restored.getNumChains() == 100 and restored.getNumAtoms() == len(positions)
    # PDBxFile rounds cell lengths to four decimal places in angstroms.
    np.testing.assert_allclose(
        restored.getUnitCellDimensions().value_in_unit(u.nanometer),
        box,
        rtol=0,
        atol=5.1e-6,
    )
    assert [r.id for r in restored.residues()] == [r.id for r in top.residues()]
    sim.context.setPositions(positions * u.nanometer)
    sim.context.setVelocities(velocities * u.nanometer / u.picosecond)
    advance(sim, "production", directory, 2 * FRAME, stop_marker=None)
    del sim
    restarted = simulation(top, xml, box, seed, "production")
    restarted.loadCheckpoint(str(directory / "checkpoint.chk"))
    assert restarted.currentStep == 2 * FRAME
    advance(restarted, "production", directory, 3 * FRAME, stop_marker=None)
    from cg_simulation.segments import frames

    sequence = list(frames(directory, 0, 3 * FRAME))
    assert [row[0] for row in sequence] == [FRAME, 2 * FRAME, 3 * FRAME]
    assert all(np.allclose(row[2], box) for row in sequence)
    print(
        f"PASS: direct slab {old.tolist()} -> {box.tolist()}, fixed-box NVT, "
        "CUDA mmCIF/XTC/pressure/restart",
        flush=True,
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("construct", choices=NAMES)
    mode = args.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=("npt", "warm", "production"))
    mode.add_argument("--smoke", type=Path, metavar="COMPRESSED_FIXTURE")
    args.add_argument(
        "--npt-checkpoint",
        type=Path,
        help="read-only NPT checkpoint fixture for --smoke",
    )
    args.add_argument("--duration", type=int)
    args.add_argument("--temperature", type=int, default=310)
    args.add_argument("--output-root", type=Path, default=ROOT)
    args.add_argument("--slab-box", type=float, nargs=3, metavar=("LX", "LY", "LZ"))
    cfg = args.parse_args()
    root = cfg.output_root.resolve()
    if cfg.slab_box is not None and (
        cfg.stage != "warm"
        or root == ROOT
        or not np.isfinite(cfg.slab_box).all()
        or min(cfg.slab_box) <= 7
    ):
        args.error(
            "--slab-box requires a separate output root, a warm stage, and finite lengths above 7 nm"
        )
    if cfg.smoke:
        smoke_test(cfg.construct, cfg.smoke, cfg.npt_checkpoint)
    elif cfg.duration and cfg.duration > 0:
        run_stage(
            cfg.construct,
            cfg.stage,
            cfg.duration,
            cfg.temperature,
            root=root,
            slab_box=cfg.slab_box,
        )
    else:
        args.error("--stage requires a positive --duration in ns")
