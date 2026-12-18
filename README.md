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
python -m conformation.metrics
python -m secondary_structure.block_statistics
python -m phase_behavior.regional_fit --original
python -m transport.refit_msd
```

The tests use synthetic arrays. The other commands read the companion deposit. For a complete integrity check, run `python verify_dataset.py`. It verifies SHA-256 hashes, construct coverage, topology order, atom counts, timestamps, coordinates and periodic boxes. MDAnalysis may create hidden trajectory index caches when loading XTC files.

## What can be reproduced

The deposit samples coordinates every **1 ns**. It contains the physical REST3 state, 24 fixed slabs and three 310 K cubes. For each construct, 301 AA frames fall in the inclusive 100–400 ns window. The original AA statistics used 7,501 frames spaced by 40 ps. The 310 K slab contact analysis uses precisely the archived 501–3,000 ns frames. Cube pressure tensors retain 1 ps resolution. Other estimates from subsampled coordinates can differ from the full analyses.

The `--original` density fit and `transport.refit_msd` use separate original numerical tables in the deposit. These recover the original fits without replacing outputs derived from the 1 ns coordinates. Clustering the subset is a demonstration with perplexity 100. The original perplexity of 400 exceeds the sample count of the subset.

| Method | Directory | Primary output or input |
| --- | --- | --- |
| Physical-state mass-weighted Rg, LCPO and Cα alignment | [conformation](conformation/) | Per-frame tables, common-core and whole-chain metrics |
| Secondary structure and 50 ns block statistics | [secondary_structure](secondary_structure/) | CPPTRAJ inputs and residue/region summaries |
| RMSD, t-SNE and K-means | [clustering](clustering/) | K10 assignments and representative structures |
| Occupied-bin free energies | [free_energy](free_energy/) | Rg and secondary-structure histograms at 300 K |
| Correlated motion | [correlated_motion](correlated_motion/) | Matched regions of large DCCM change |
| GetContacts and residue-pair occupancy | [intrachain_contacts](intrachain_contacts/) | Interaction classes, backbone/side-chain unions, NAC association |
| Contact area and solvent exposure | [surface_area](surface_area/) | Regional areas, residue SASA and virtual truncations |
| Exchange statistics | [replica_exchange](replica_exchange/) | Adjacent-state acceptance, walker histories and energies |
| WT validation | [experimental_validation](experimental_validation/) | Chemical shifts, CD, secondary structure and SAXS |
| Per-residue properties | [sequence_properties](sequence_properties/) | Charge class and normalized hydropathy |
| Slab densities and pressure anisotropy | [phase_behavior](phase_behavior/) | Five-block profiles, coexistence checks and regional extrapolation |
| Central-slab chain contacts | [interchain_contacts](interchain_contacts/) | Full and common-site probabilities and differences |
| Diffusion and viscosity | [transport](transport/) | MSD, Green–Kubo integration and Maxwell fits |
| Simulation methods | [rest3_setup](rest3_setup/) and [cg_simulation](cg_simulation/) | Hamiltonian transformation, CG model and production drivers |

## Atomistic workflow

Run `conformation.metrics` first. It uses the deposited CPPTRAJ tables and per-atom masses. The common alignment group contains the Cα atoms of residues 41–140. The deposition uses the original output rows matching the selected coordinates. To regenerate the tables independently with CPPTRAJ on PATH, run `python -m secondary_structure.cpptraj`. This writes separate copies under `outputs/cpptraj/`.

```bash
python -m secondary_structure.block_statistics
python -m free_energy.landscape
python -m correlated_motion.dccm_regions
python -m clustering.k10
```

The free-energy tables use the observed count ratio to the most populated bin. Empty bins are omitted. To analyze the original AA data, supply the same directory layout with 10,001 frames and matching full CPPTRAJ tables per construct. Set `ASYN_AA_PS=40` and use a separate output path. This selects the original 7,501-frame window and perplexity 400. The AA source topology is capped. The PDB and atom-mass table must match the protein-only XTC.

For contacts, set `GETCONTACTS` to the directory containing `get_dynamic_contacts.py`. Run the first command with the Python environment containing GetContacts and its VMD bindings. Run the other commands in the analysis environment. Surface calculations require a C++ compiler with OpenMP and CPPTRAJ.

```bash
python -m intrachain_contacts.getcontacts_events
python -m intrachain_contacts.regional
python -m intrachain_contacts.backbone
g++ -O3 -fopenmp -fPIC -shared surface_area/area.cpp -o surface_area/area.so
python -m surface_area.measure
python -m surface_area.merged
python -m surface_area.residue_sasa
python -m surface_area.virtual
```

N1, N2, N3, NAC and CTD span 1–6, 7–40, 41–60, 61–95 and 96–140. Regional totals sum unique pairs within each of six interaction classes per frame, including hydrophobic contacts. They use no extra sequence-separation filter. The backbone and side-chain analysis uses the original five-class event definition and counts unions. The four-residue separation criterion applies to backbone hotspot selection and DCCM difference regions. Virtual deletions remove ACE along with the N-terminal residues and leave the retained coordinates fixed.

## Coarse-grained workflow

The [CG reader](cg_io/) checks the production clock and cell and uses the deposited HPS bead masses. Existing trajectories require no simulation engine.

```bash
python -m sequence_properties.residues
python -m interchain_contacts.sample
python -m interchain_contacts.regions
python -m phase_behavior.slab
python -m phase_behavior.regional_fit
python -m transport.cube_transport
python -m transport.cube_viscosity
```

- Both chain centers must be in the central 10 nm slab. Contacts use a minimum-image cutoff of 0.85 nm and a directed chain-pair denominator. Common-site comparisons require both residues in 41–140.
- Slab analysis uses (500, 3000] ns in five consecutive 500 ns blocks. Pass a temperature such as `310` to process one temperature. The combined fit requires all eight tables. It extrapolates regional densities from 290–350 K with exponent 0.325. Stable coexistence remains unconfirmed. The pressure anisotropy gives an apparent tension.
- Cube MSD uses 1,000–2,500 ns at 1 ns intervals. The original MSD used 0.5 ns sampling after unwrapping at 0.1 ns. Diffusion is one sixth of the fitted MSD slope. Run the cube transport calculation before viscosity, which checks the Green–Kubo integral and evaluates sensitivity to pressure sampling. Each construct has its own density.

## Additional inputs and simulation methods

**Replica exchange.** The deposit includes the reconstructed event and energy tables under `observables/replica_exchange/`. Reconstructing those tables with `python -m replica_exchange.analyze` requires the original log and EDR segments, `pyedr` and `mda-xdrlib`. Supply the files relative to `ASYN_DATA/replica_exchange/` as listed in [the input manifest](replica_exchange/source_manifest.json). Each source is checked by size and SHA-256.

**WT validation.** Supply the original experimental inputs in `outputs/experimental_validation/data/experimental/`. The filenames are `roche2013_400_SI.pdf`, `ahmed2021_SAXS_fit.dat`, `SESCA_Map_DSSP-T.dat`, `Dreier2025_AcWT_pH6_5_original.txt` and `Dreier2025_AcWT_pH5_5_original.txt`. Use PyMuPDF and `python -m experimental_validation.parse_roche_experiment`. Process the resulting shift file with CheSPI and save the raw populations in `raw_populations_Roche2013_AcWT_chespi.txt`. Set `SPARTA_DIR` and `PEPSI_SAXS` for the external predictors. Run `python -m experimental_validation.calculate_forward_observables` followed by `python -m experimental_validation.validation`. Obtain the external software and experimental inputs from their original sources.

**REST3.** The production build used a99SB-disp, GROMACS 2022.6 and PLUMED 2.9.0 with 300 K thermostats, 2 fs integration and exchange attempts every 1,000 steps. The [12-state ladder](rest3_setup/rest3_ladder.tsv) specifies the Hamiltonian scaling. For a fully expanded topology, use `mark_rest3_hot_atoms.py` with its input, output, report and expected hot-atom count options (2,021 / 1,917 / 1,425). In an isolated working copy of `rest3_setup/`, pass the intra-chain scale, kappa, marked topology and destination to `bash gennewtop.sh`. Full solvated input systems are separate.

**CG setup.** Use a dedicated simulation environment with OpenABC 1.0.9, OpenMM 8.6.1, MDTraj 1.11.1 and CUDA. The original runs used NumPy 2.4.6 and SciPy 1.17.1. The optional production drivers use full-resolution K10 centers and populations, packed starting coordinates and compression states. The study used 100 chains, 200 ns of NPT compression at 150 K, a 15 × 15 × 150 nm slab, 150 ns warm-up and 3,000 ns of analyzed production. The separate cubes used 100 ns equilibration and 2,500 ns production. Consult the `--help` options of `cg_simulation.prepare`, `cg_simulation.run` and `cg_simulation.cube` with `python -m` in the simulation environment. The analysis commands above never launch simulations.

## Attribution

The REST3 transformation scripts derive from [AR-NTD_MD](https://github.com/Kai-Zhu-2001/AR-NTD_MD/tree/c80e2a356650117d3d47df223281b017477e4364). Their [MIT notice](rest3_setup/LICENSE-AR-NTD.txt) applies to those sources. External packages retain their own licenses.
