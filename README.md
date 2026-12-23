# N-Terminal Truncation of α-Synuclein

How does removing the first six or forty residues of α-synuclein affect the conformations of individual chains and the contacts they form in multichain systems? This repository contains simulation setup and analysis code for full-length α-synuclein (1–140) and two N-terminal truncations (7–140 and 41–140). All three constructs retain full-length residue numbering.

We use all-atom REST3 simulations to examine monomer structure and solvent exposure. Coarse-grained HPS-Urry simulations of 100 chains probe density profiles, transport and intermolecular contacts.

## Contents

The directory numbers follow the Methods section. The [usage guide](USAGE.md) gives the order in which to run the analyses.

### All-atom simulations and monomer analysis

- [aa01_system_setup](aa01_system_setup/) defines the constructs and marks protein and cap atoms for REST3 scaling.
- [aa02_rest3](aa02_rest3/) provides the 12-state Hamiltonian ladder, topology transformations and replica exchange statistics.
- [aa03_wt_validation](aa03_wt_validation/) compares the full-length ensemble with NMR, circular dichroism and small-angle X-ray scattering measurements.
- [aa04_conformation](aa04_conformation/) calculates radii of gyration, secondary structure, conformational clusters and free-energy landscapes.
- [aa05_regional_contacts](aa05_regional_contacts/) counts intramolecular interactions within and between five sequence regions.
- [aa06_sasa_csa](aa06_sasa_csa/) measures solvent exposure and contact surface area, including virtual truncations of full-length structures.
- [aa07_dccm_hotspots](aa07_dccm_hotspots/) identifies changes in correlated motion and maps backbone and side-chain contact hotspots.

### Coarse-grained simulations and condensate analysis

- [cg08_model_assembly](cg08_model_assembly/) defines the HPS-Urry model and assembles 100 chains from representative monomer conformations.
- [cg09_slab_phase_behavior](cg09_slab_phase_behavior/) runs slab simulations, calculates 290–380 K axial density profiles and 310 K density ratios, and fits regional densities over 290–360 K.
- [cg10_viscosity](cg10_viscosity/) runs cubic-box simulations and estimates zero-shear viscosity from pressure fluctuations.
- [cg11_msd_diffusion](cg11_msd_diffusion/) calculates mean squared displacements and self-diffusion coefficients for residue beads and chain centers of mass.
- [cg12_contacts_310k](cg12_contacts_310k/) quantifies intrachain and interchain contacts across all 100 chains of the 310 K slab and compares shared residue pairs.

## Software requirements

Core analyses use Python 3.11 or later on Linux with the packages in [requirements.txt](requirements.txt). Some workflows also use CPPTRAJ, GetContacts or external predictors. The original simulations used GROMACS with PLUMED for REST3 and OpenMM with OpenABC for HPS-Urry.

## Data availability

The companion dataset, `mdtraj`, contains trajectories, matching topologies, pressure records and numerical tables. These files are separate from the GitHub repository. The [data guide](USAGE.md#companion-data) describes the expected layout and the inputs needed for each analysis.

## Usage

Run the [unit tests](tests/) with `python -m unittest discover -s tests` after installing the Python dependencies. The tests use synthetic data. See [USAGE.md](USAGE.md) for installation, data verification, analysis commands and expected outputs.

## Acknowledgments

The REST3 topology transformation scripts derive from [AR-NTD_MD](https://github.com/Kai-Zhu-2001/AR-NTD_MD/tree/c80e2a356650117d3d47df223281b017477e4364). The [MIT license notice](aa02_rest3/LICENSE-AR-NTD.txt) covers those scripts.
