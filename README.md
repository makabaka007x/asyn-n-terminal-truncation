# N-terminal truncation of α-synuclein

Numerical analysis and simulation setup for α-synuclein 1–140, 7–140 and 41–140. Residues use full-length numbering throughout. This repository accompanies a separate trajectory deposit named `mdtraj`. It contains no trajectories, private job scripts, figure rendering routines or curve smoothing.

## Quick start

Use Python 3.11 or newer on Linux. Place the unpacked data directory next to the repository or set `ASYN_DATA` to the directory containing `trajectories.csv`. Run the commands from the repository root. Results are written under `outputs/`. Set `ASYN_OUTPUT` to a fresh directory when switching data sources or sampling intervals.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python verify_dataset.py --quick
python -m aa04_conformation.ensemble_metrics
python -m aa04_conformation.secondary_structure
python -m cg09_slab_phase_behavior.critical_temperature --original
python -m cg11_msd_diffusion.refit_msd
```

The tests use synthetic arrays. The other commands read the companion deposit. For a complete integrity check, run `python verify_dataset.py`. It verifies SHA-256 hashes, construct coverage, topology order, atom counts, timestamps, coordinates and periodic boxes. MDAnalysis may create hidden trajectory index caches when loading XTC files.

## What can be reproduced

The deposit samples coordinates every **1 ns**. It contains the physical REST3 state, 24 fixed slabs and three 310 K cubes. For each construct, 301 AA frames fall in the inclusive 100–400 ns window. The original AA statistics used 7,501 frames spaced by 40 ps. The 310 K slab contact analysis uses precisely the archived 501–3,000 ns frames. Cube pressure tensors retain 1 ps resolution. Other estimates from subsampled coordinates can differ from the full analyses.

The `--original` density fit and `cg11_msd_diffusion.refit_msd` use separate original numerical tables in the deposit. These recover the original fits without replacing outputs derived from the 1 ns coordinates. Clustering the subset is a demonstration with perplexity 100. The original perplexity of 400 exceeds the sample count of the subset.

## Methods and code

The prefixes follow the twelve Methods subsections in manuscript order. **AA** covers the all-atom monomer and **CG** covers the coarse-grained systems. Each directory is a Python package. Use the commands below for execution order. In particular, the WT comparison in AA03 reads the secondary-structure assignments prepared in AA04.

| Section | Directory | Functions and entry points |
| --- | --- | --- |
| 01 | [aa01_system_setup](aa01_system_setup/) | Construct definitions, residue numbering and hot-atom selection in an expanded topology |
| 02 | [aa02_rest3](aa02_rest3/) | REST3 scaling, the 12-state ladder and exchange statistics |
| 03 | [aa03_wt_validation](aa03_wt_validation/) | WT chemical shifts, secondary structure, SAXS and CD |
| 04 | [aa04_conformation](aa04_conformation/) | Rg, CPPTRAJ assignments, block statistics, K10 clustering and free-energy landscapes |
| 05 | [aa05_regional_contacts](aa05_regional_contacts/) | GetContacts events and five-region intramolecular interaction counts |
| 06 | [aa06_sasa_csa](aa06_sasa_csa/) | Residue SASA, virtual N-terminal truncation and regional contact surface area |
| 07 | [aa07_dccm_hotspots](aa07_dccm_hotspots/) | DCCM differences, backbone and side-chain contact occupancy and hotspot representatives |
| 08 | [cg08_model_assembly](cg08_model_assembly/) | HPS-Urry model parameters, sequence properties, multichain packing and CG trajectory utilities |
| 09 | [cg09_slab_phase_behavior](cg09_slab_phase_behavior/) | Slab simulation, density profiles, pressure anisotropy and regional extrapolation |
| 10 | [cg10_viscosity](cg10_viscosity/) | Cube simulation, joint transport driver, Green–Kubo integration and zero-shear viscosity |
| 11 | [cg11_msd_diffusion](cg11_msd_diffusion/) | Bead and chain MSDs, self-diffusion and fits to the archived lag series |
| 12 | [cg12_contacts_310k](cg12_contacts_310k/) | Intra- and interchain contacts at 310 K, common-site probabilities and regional differences |

## Atomistic workflow

Run `aa04_conformation.ensemble_metrics` first. It uses the deposited CPPTRAJ tables and per-atom masses. The common alignment group contains the Cα atoms of residues 41–140. The deposit uses the original output rows matching the selected coordinates. To regenerate the tables independently with CPPTRAJ on PATH, run `python -m aa04_conformation.run_cpptraj`. This writes separate copies under `outputs/cpptraj/`.

```bash
python -m aa04_conformation.secondary_structure
python -m aa04_conformation.free_energy
python -m aa04_conformation.clustering_k10
```

The free-energy tables use the observed count ratio to the most populated bin. Empty bins are omitted. To analyze the original AA data, supply the same directory layout with 10,001 frames and matching full CPPTRAJ tables per construct. Set `ASYN_AA_PS=40` and use a separate output path. This selects the original 7,501-frame window and perplexity 400. The AA source topology is capped. The PDB and atom-mass table must match the protein-only XTC.

For contacts, set `GETCONTACTS` to the directory containing `get_dynamic_contacts.py`. Run the first command with the Python environment containing GetContacts and its VMD bindings. The AA07 DCCM step requires the matrices from AA04. The backbone and side-chain analysis reads the event file from AA05. Run the other commands in the analysis environment. Surface calculations require a C++ compiler with OpenMP and CPPTRAJ.

```bash
python -m aa05_regional_contacts.getcontacts_events
python -m aa05_regional_contacts.region_pairs
g++ -O3 -fopenmp -fPIC -shared aa06_sasa_csa/area.cpp -o aa06_sasa_csa/area.so
python -m aa06_sasa_csa.regional_csa
python -m aa06_sasa_csa.combined_n_terminal_csa
python -m aa06_sasa_csa.residue_sasa
python -m aa06_sasa_csa.virtual_truncation
python -m aa07_dccm_hotspots.dccm_regions
python -m aa07_dccm_hotspots.backbone_sidechain
```

N1, N2, N3, NAC and CTD span 1–6, 7–40, 41–60, 61–95 and 96–140. Regional totals sum unique pairs within each of six interaction classes per frame, including hydrophobic contacts. They use no extra sequence-separation filter. The backbone and side-chain analysis uses the original five-class event definition and counts unions. The four-residue separation criterion applies to backbone hotspot selection and DCCM difference regions. Virtual deletions remove ACE along with the N-terminal residues and leave the retained coordinates fixed.

## Coarse-grained workflow

The [CG trajectory reader](cg08_model_assembly/trajectory.py) checks the production clock and cell and uses the deposited HPS bead masses. Existing trajectories require no simulation engine.

```bash
python -m cg08_model_assembly.residue_properties
python -m cg09_slab_phase_behavior.density_profiles
python -m cg09_slab_phase_behavior.critical_temperature
python -m cg10_viscosity.cube_transport
python -m cg10_viscosity.zero_shear_viscosity
python -m cg11_msd_diffusion.refit_msd
python -m cg12_contacts_310k.sample_contacts
python -m cg12_contacts_310k.regional_probabilities
```

- Both chain centers must be in the central 10 nm slab. Contacts use a minimum-image cutoff of 0.85 nm and a directed chain-pair denominator. Common-site comparisons require both residues in 41–140.
- Slab analysis uses (500, 3000] ns in five consecutive 500 ns blocks. Pass a temperature such as `310` to process one temperature. The combined fit requires all eight tables. It extrapolates regional densities from 290–350 K with exponent 0.325. Stable coexistence remains unconfirmed. The pressure anisotropy gives an apparent tension.
- Cube MSD uses 1,000–2,500 ns at 1 ns intervals. The original MSD used 0.5 ns sampling after unwrapping at 0.1 ns. Diffusion is one sixth of the fitted MSD slope. The CG10 driver `cube_transport` calls the CG11 MSD functions and writes both MSD and Green–Kubo tables. Run it before `zero_shear_viscosity`, which checks the integral and evaluates sensitivity to pressure sampling. The separate CG11 command `refit_msd` reads the archived 0.5 ns series directly. Each construct has its own density.

## Additional inputs and simulation methods

**Replica exchange.** The deposit includes the reconstructed event and energy tables under `observables/replica_exchange/`. Reconstructing those tables with `python -m aa02_rest3.exchange_statistics` requires the original log and EDR segments, `pyedr` and `mda-xdrlib`. Supply the files relative to `ASYN_DATA/replica_exchange/` as listed in [the input manifest](aa02_rest3/source_manifest.json). Each source is checked by size and SHA-256.

**WT validation.** Supply the original experimental inputs in `outputs/experimental_validation/data/experimental/`. The filenames are `roche2013_400_SI.pdf`, `ahmed2021_SAXS_fit.dat`, `SESCA_Map_DSSP-T.dat`, `Dreier2025_AcWT_pH6_5_original.txt` and `Dreier2025_AcWT_pH5_5_original.txt`. Use PyMuPDF and `python -m aa03_wt_validation.parse_roche_experiment`. Process the resulting shift file with CheSPI and save the raw populations in `raw_populations_Roche2013_AcWT_chespi.txt`. Set `SPARTA_DIR` and `PEPSI_SAXS` for the external predictors. Run `python -m aa03_wt_validation.calculate_forward_observables` followed by `python -m aa03_wt_validation.compare_observables`. Obtain the external software and experimental inputs from their original sources.

**REST3.** The production build used a99SB-disp, GROMACS 2022.6 and PLUMED 2.9.0 with 300 K thermostats, 2 fs integration and exchange attempts every 1,000 steps. The [12-state ladder](aa02_rest3/rest3_ladder.tsv) specifies the Hamiltonian scaling. For a fully expanded topology, use `python -m aa01_system_setup.mark_rest3_hot_atoms` with its input, output, report and expected hot-atom count options (2,021 / 1,917 / 1,425). In an isolated working copy of `aa02_rest3/`, pass the intra-chain scale, kappa, marked topology and destination to `bash gennewtop.sh`. AA01 defines the three constructs and marks the hot atoms in an expanded topology. The initial PED conformer, cap templates and full solvated input systems are external inputs.

**CG setup.** Use a dedicated simulation environment with OpenABC 1.0.9, OpenMM 8.6.1, MDTraj 1.11.1 and CUDA. The original runs used NumPy 2.4.6 and SciPy 1.17.1. The optional production drivers use full-resolution K10 centers and populations, packed starting coordinates and compression states. The study used 100 chains, 200 ns of NPT compression at 150 K, a 15 × 15 × 150 nm slab, 150 ns warm-up and 3,000 ns of analyzed production. The separate cubes used 100 ns equilibration and 2,500 ns production. Consult the `--help` options of `cg08_model_assembly.multichain_assembly`, `cg09_slab_phase_behavior.slab_simulation` and `cg10_viscosity.cube_simulation` with `python -m` in the simulation environment. The analysis commands above never launch simulations.

## Attribution

The REST3 transformation scripts derive from [AR-NTD_MD](https://github.com/Kai-Zhu-2001/AR-NTD_MD/tree/c80e2a356650117d3d47df223281b017477e4364). Their [MIT notice](aa02_rest3/LICENSE-AR-NTD.txt) applies to those sources. External packages retain their own licenses.
