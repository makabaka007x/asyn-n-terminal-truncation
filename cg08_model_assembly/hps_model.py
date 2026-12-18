"""Construct the 100-chain HPS-Urry system and its model-specific bead charges."""

import numpy as np
import openmm as mm
from openabc.forcefields import HPSModel
from openabc.forcefields.parsers import HPSParser
from openmm import app
from openmm import unit as u


def vectors(lengths):
    return tuple(mm.Vec3(*p) for p in np.diag(lengths)) * u.nanometer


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
