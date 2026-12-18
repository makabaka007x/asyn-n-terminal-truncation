"""Restartable 310 K cubic HPS-Urry simulations at chosen regional densities."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from openmm import Context, Platform, Vec3, VerletIntegrator, XmlSerializer
from openmm import unit as u

from cg08_model_assembly.hps_model import vectors
from cg09_slab_phase_behavior.slab_simulation import (
    DT,
    FRAME,
    MOLAR,
    NAMES,
    NPT_K,
    NS,
    ROOT,
    advance,
    atomic,
    inputs,
    load_state,
    minimum_ok,
    save_state,
    save_topology,
    simulation,
    state_arrays,
    whole,
)
from settings import DATA

TEMPERATURE = 310
WARM_NS = 100
RAMP_NS = 80
PRODUCTION_NS = 2500
PRESSURE_INTERVAL = 100  # 1 ps at 10 fs per step.
PRESSURE_CONVERSION = 16.605390671738  # kJ/mol/nm³ to bar
TENSOR_AXES = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def atomic_pressure(context, positions, velocities, box, masses):
    """Atomic pressure from kinetic flux and affine energy derivatives."""
    energy_unit = u.kilojoule_per_mole
    strain = 1e-4
    volume = np.linalg.det(box)
    result = []
    for j, k in TENSOR_AXES:
        energies = []
        for direction in (-1, 1):
            deformed_box = box.copy()
            deformed_box[:, j] += direction * strain * box[:, k]
            deformed = positions.copy()
            deformed[:, j] += direction * strain * positions[:, k]
            context.setPeriodicBoxVectors(
                *(Vec3(*v) * u.nanometer for v in deformed_box)
            )
            context.setPositions(deformed * u.nanometer)
            state = context.getState(getEnergy=True)
            energies.append(state.getPotentialEnergy().value_in_unit(energy_unit))
        virial = -(energies[1] - energies[0]) / (2 * strain)
        kinetic = np.dot(masses, velocities[:, j] * velocities[:, k])
        result.append((kinetic + virial) * PRESSURE_CONVERSION / volume)
    return result


class TensorPressure:
    columns = (
        "Pxx_bar",
        "Pyy_bar",
        "Pzz_bar",
        "Pxy_bar",
        "Pxz_bar",
        "Pyz_bar",
        "Lz_nm",
    )

    def __init__(self, sim, temperature):
        system = XmlSerializer.deserialize(XmlSerializer.serialize(sim.system))
        # CUDA chooses its periodic-box kernels at context creation.
        # Only the pressure context needs to support the affine shears.
        a, b, c = system.getDefaultPeriodicBoxVectors()
        c += Vec3(0, 1e-4, 0) * u.nanometer
        system.setDefaultPeriodicBoxVectors(a, b, c)
        self.integrator = VerletIntegrator(DT * u.picosecond)
        self.context = Context(
            system,
            self.integrator,
            Platform.getPlatformByName("CUDA"),
            {"Precision": "double"},
        )
        self.masses = np.array(
            [
                sim.system.getParticleMass(i).value_in_unit(u.dalton)
                for i in range(sim.system.getNumParticles())
            ]
        )

    def sample(self, sim):
        state = sim.context.getState(getPositions=True, getVelocities=True)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        positions = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        velocities = state.getVelocities(asNumpy=True).value_in_unit(
            u.nanometer / u.picosecond
        )
        result = [
            *atomic_pressure(self.context, positions, velocities, box, self.masses),
            box[2, 2],
        ]
        if not np.isfinite(result).all():
            raise ValueError("nonfinite cube pressure tensor")
        return result


def target_density(name):
    """Use the construct-specific density recorded for the original cube."""
    meta = json.loads((DATA / "cg/cube" / name / "310K/target.json").read_text())
    density = float(meta["target_density_mg_ml"])
    if not np.isfinite(density) or density <= 0 or meta["construct"] != name:
        raise ValueError(f"Invalid density for {name}")
    return density


def build(sim, positions, old_box, box, masses):
    current = old_box
    stages = max(1, int(np.ceil(np.max(abs(np.log(box / old_box))) / np.log(1.025))))
    for fraction in np.linspace(1 / stages, 1, stages):
        new = old_box * (box / old_box) ** fraction
        chains = whole(positions.reshape(100, -1, 3), current)
        centers = np.average(chains, axis=1, weights=masses)
        targets = (centers % current) * new / current
        mapped = chains + (targets - centers)[:, None]
        np.testing.assert_allclose(
            np.diff(mapped, axis=1), np.diff(chains, axis=1), atol=1e-10
        )
        sim.context.setPeriodicBoxVectors(*vectors(new))
        sim.context.setPositions(mapped.reshape(-1, 3) * u.nanometer)
        sim.minimizeEnergy(maxIterations=1000)
        if not minimum_ok(sim):
            raise ValueError(f"Periodic bead overlap at {new.tolist()} nm")
        positions, _, current = state_arrays(sim.context)
    return positions


def plan_target(name, masses):
    density = target_density(name)
    length = (MOLAR * 100 * masses.sum() / (1000 * density)) ** (1 / 3)
    return {
        "construct": name,
        "temperature_K": TEMPERATURE,
        "chains": 100,
        "density_source": "310 K fixed slab, OpenABC central region, 0.5–3 μs",
        "density_status": "central density; stable coexistence not established",
        "target_density_mg_ml": density,
        "molar_mass_g_mol": float(masses.sum()),
        "side_nm": float(length),
    }


def run(name, root, mode):
    top, xml, masses, data = inputs(name, root)
    metadata = plan_target(name, masses)
    print(json.dumps(metadata), flush=True)
    if mode == "target":
        return
    is_pilot = mode == "pilot"
    base = ROOT / ("cube-smoke" if is_pilot else "runs/cube") / name / "310K"
    stop = ROOT / "STOP"
    directory = base / ("production" if is_pilot else mode)
    directory.mkdir(parents=True, exist_ok=True)
    side = metadata["side_nm"]
    box = np.full(3, side)
    seed = data.get("dynamics_seed", data["seed"]) + 902031
    if is_pilot:
        seed += 10
    stage = "warm" if mode == "equil" else "production"
    target = {
        "equil": WARM_NS * NS,
        "production": PRODUCTION_NS * NS,
        "pilot": 5 * FRAME,
    }[mode]
    checkpoint = directory / "checkpoint.chk"
    final = directory / "final.npz"
    if final.exists():
        with np.load(final) as state:
            assert int(state["step"]) == target
            np.testing.assert_allclose(state["box"], box)
        return
    sim = simulation(top, xml, box, seed + (stage == "production"), stage, TEMPERATURE)
    if checkpoint.exists():
        sim.loadCheckpoint(str(checkpoint))
        if sim.currentStep > target:
            raise ValueError(f"{name}: checkpoint has passed the target")
        np.testing.assert_allclose(state_arrays(sim.context)[2], box)
    elif stage == "warm" or is_pilot:
        accepted = int((root / "npt.accepted").read_text())
        source = root / "runs" / name / "npt" / "final.npz"
        with np.load(source) as state:
            if int(state["step"]) != accepted * NS:
                raise ValueError(
                    f"{name}: compressed state does not match the accepted NPT step"
                )
            positions = build(sim, state["positions"], state["box"], box, masses)
        sim.context.setVelocitiesToTemperature(
            (TEMPERATURE if is_pilot else NPT_K) * u.kelvin, seed + 2
        )
        save_topology(base / "topology.cif", top, positions)
        atomic(base / "target.json", json.dumps(metadata, indent=2).encode())
    else:
        positions, velocities, actual = load_state(base / "equil" / "final.npz")
        np.testing.assert_allclose(actual, box)
        sim.context.setPositions(positions * u.nanometer)
        sim.context.setVelocities(velocities * u.nanometer / u.picosecond)
    kwargs = dict(
        temperature=TEMPERATURE,
        stop_marker=stop,
        pressure_type=TensorPressure,
        sample_interval=PRESSURE_INTERVAL if stage == "production" else NS,
        ramp_ns=RAMP_NS,
    )
    if is_pilot and sim.currentStep < 2 * FRAME:
        advance(sim, stage, directory, 2 * FRAME, **kwargs)
        del sim
        sim = simulation(top, xml, box, seed + 1, stage, TEMPERATURE)
        sim.loadCheckpoint(str(checkpoint))
        assert sim.currentStep == 2 * FRAME
    advance(sim, stage, directory, target, **kwargs)
    if is_pilot:
        from cg09_slab_phase_behavior.restart_segments import frames, segments

        records = list(frames(directory, FRAME, target))
        assert [r[0] for r in records] == list(range(FRAME, target + 1, FRAME))
        np.testing.assert_allclose(
            np.array([r[2] for r in records]), np.tile(box, (len(records), 1))
        )
        samples = {}
        for segment, start, end in segments(directory):
            with segment.with_suffix(".csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    step = int(row["step"])
                    if start < step <= min(end, target):
                        samples[step] = [
                            float(row[k]) for k in TensorPressure.columns[:6]
                        ]
        assert sorted(samples) == list(
            range(PRESSURE_INTERVAL, target + 1, PRESSURE_INTERVAL)
        )
        assert np.isfinite(list(samples.values())).all()
        print(
            f"PASS box, six pressure components and checkpoint restart ({len(samples)} samples)",
            flush=True,
        )
    save_state(directory, sim)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("construct", choices=NAMES)
    parser.add_argument("mode", choices=("target", "pilot", "equil", "production"))
    parser.add_argument("--slab-root", type=Path, default=ROOT / "fixed-15x15x150")
    args = parser.parse_args()
    run(args.construct, args.slab_root, args.mode)
