# Running the α-synuclein analyses

[Repository overview](README.md) · [Installation](#installation) · [Companion data](#companion-data) · [Monomer analysis](#monomer-analysis) · [Multichain analysis](#multichain-analysis) · [Simulation setup](#simulation-setup)

The directory numbers follow the manuscript. Run the commands from the repository root in the order shown for your analysis. The analysis commands read existing data. Only the optional [simulation setup](#simulation-setup) section describes how to start new simulations.

## Installation

Use Bash on Linux with Python 3.11 or later. If you already have the repository, start with the virtual environment command.

```bash
git clone https://github.com/makabaka007x/asyn-n-terminal-truncation.git
cd asyn-n-terminal-truncation
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The tests check time blocks, periodic contacts, paired density ratios, the fit window, mean squared displacement (MSD) and diffusion. They use synthetic arrays and work without the companion data. Install the extra tools only for the workflows that use them.

## Companion data

Set `ASYN_DATA` to the directory containing `trajectories.csv`. The example assumes that the repository and `mdtraj` share a parent directory. If your data are elsewhere, replace the example path with the absolute path to your dataset. Use a separate output directory for each dataset to avoid mixing cached coordinates, distances or predictions.

```bash
export ASYN_DATA="$PWD/../mdtraj"
export ASYN_OUTPUT="$PWD/outputs"
python verify_dataset.py --quick
```

The quick check inspects the inventory, topology order, frame counts, selected timestamps and box dimensions. For the full archive, run `python verify_dataset.py` to verify SHA-256 checksums and read every coordinate frame. Keep the original archive layout intact for that check. MDAnalysis may create hidden XTC index files.

In the paths below, `K` stands for `1-140`, `7-140` or `41-140`. Replace `T` with a temperature directory such as `310K`. Output paths in this guide are relative to `ASYN_OUTPUT`.

| Input under `ASYN_DATA` | Used for |
| --- | --- |
| `aa/K/` | Physical-state protein coordinates in `trajectory.xtc`, matching `topology.pdb`, `masses.csv` and CPPTRAJ tables in `metrics/` |
| `cg/chains/K.json` | Construct sequence, residue numbering and bead masses |
| `cg/slab/K/T/` | Slab coordinates, `topology.cif` and directional pressure in `pressure.csv.gz` |
| `cg/cube/K/310K/` | Cube coordinates, `topology.cif`, pressure tensor and construct-specific `target.json` |
| `observables/` | Original density, MSD and replica exchange tables |

### Refit the original numerical tables

These two commands need only the indicated tables. They run independently of the trajectory analysis and write to separate `original/` directories.

```bash
python -m cg09_slab_phase_behavior.critical_temperature --original
python -m cg11_msd_diffusion.refit_msd
```

| Source in `observables/` | Output |
| --- | --- |
| `phase-density.csv` and the three `*_310K_openabc_profiles.csv` tables | `phase_behavior/original/exploratory_regional_fit.csv` and `phase_behavior/original/density_ratio_310K.csv` |
| `K-MSD.csv` for each construct | `transport/original/diffusion.csv` |

Use the `--original` command above for the values in Fig. 6d, Fig. 6g and Fig. S18. Coordinates in the companion trajectories are subsampled. Recomputing densities from them can change the fitted intercepts and density ratios slightly. The line fitted to temperature versus the scaled half-difference uses eight points (290–360 K). The mean of the central and outer densities is fitted separately as a linear function of temperature.

## Monomer analysis

### Ensemble metrics and clustering

Start with AA04. It creates the secondary-structure assignments used by AA03, the surface-area series used by AA05, the source manifest used by AA06 and the correlation matrices used by AA07.

```bash
python -m aa04_conformation.ensemble_metrics
python -m aa04_conformation.secondary_structure
python -m aa04_conformation.free_energy
python -m aa04_conformation.clustering_k10
python -m aa07_dccm_hotspots.dccm_regions
```

The main window is 100–400 ns. The alignment uses Cα atoms of residues 41–140 and the full-length reference at 100 ns. Check `basic/qa/core_data_checks.json` and `basic/data/core/window_summary.csv` first.

- `basic/data/secondary_structure/` contains residue assignments and summaries with 50 ns block statistics.
- `basic/data/FEL/` gives the observed probabilities and relative free energies of occupied bins. The most populated bin sets the zero of free energy.
- `cluster/assignments/K/` contains cluster populations and frame assignments. Representative structures are under `cluster/representatives/K/`.
- `basic/data/matrices/delta_regions.csv` lists matched changes in dynamic cross-correlation.

The companion data support a clustering demonstration with t-SNE perplexity 100. Reproducing the original K10 analysis requires the full 10,001-frame AA series and matching CPPTRAJ tables. For that dataset, point `ASYN_DATA` at its root, set `ASYN_AA_PS=40`, select a fresh `ASYN_OUTPUT` and rerun AA04. This selects 7,501 analysis frames and perplexity 400. Run `unset ASYN_AA_PS` when returning to the companion dataset.

To regenerate the secondary-structure and LCPO tables independently, put `cpptraj` on `PATH` and run `python -m aa04_conformation.run_cpptraj`. Compare the tables under `cpptraj/K/` with `aa/K/metrics/` in the input dataset. AA04 reads the input tables, so regenerating them leaves the original analysis inputs unchanged.

### Intramolecular interactions and contact hotspots

Set `GETCONTACTS` to the directory containing `get_dynamic_contacts.py`. Use the Python interpreter with GetContacts, NumPy and VMD bindings for event generation. Replace the two example paths below with your installation paths.

```bash
export GETCONTACTS=/path/to/getcontacts
export GETCONTACTS_PYTHON=/path/to/getcontacts-environment/bin/python
"$GETCONTACTS_PYTHON" -m aa05_regional_contacts.getcontacts_events
python -m aa05_regional_contacts.region_pairs
python -m aa07_dccm_hotspots.backbone_sidechain
```

AA05 writes two event definitions under `basic/data/getcontacts/K/`. The regional analysis counts each residue pair once per interaction class per frame, then adds the six classes, including hydrophobic contacts. It applies no additional sequence-separation filter. The five regions are N1 (1–6), N2 (7–40), N3 (41–60), NAC (61–95) and CTD (96–140).

AA07 uses the union of five contact classes for backbone and side-chain occupancies. The four-residue separation criterion applies to backbone hotspot selection and to DCCM difference regions. Check `basic/data/regional/` for the regional tables and `basic/intrachain_contacts/backbone/data/` for contact matrices and representative frames.

### Solvent exposure and contact surface area

Use a C++ compiler with OpenMP for contact surface area (CSA). The last two commands require CPPTRAJ. All four analyses use the AA04 source manifest.

```bash
g++ -O3 -fopenmp -fPIC -shared aa06_sasa_csa/area.cpp -o aa06_sasa_csa/area.so
python -m aa06_sasa_csa.regional_csa
python -m aa06_sasa_csa.combined_n_terminal_csa
python -m aa06_sasa_csa.residue_sasa
python -m aa06_sasa_csa.virtual_truncation
```

Results appear in `surface_area/`. The combined analysis treats N1 and N2 as one segment in the full-length construct. The virtual truncation control removes ACE and residues 1–6 or 1–40 from the full-length coordinates without relaxation or recapping. CPPTRAJ counts ACE as the first topology residue.

### Experimental comparison of the full-length ensemble

Run AA04 first. Install PyMuPDF and create the input directory for the experimental data.

```bash
python -m pip install PyMuPDF
export EXP="$ASYN_OUTPUT/experimental_validation/data/experimental"
mkdir -p "$EXP"
```

Obtain the source files separately and place them in `$EXP` using these names.

| File | Input |
| --- | --- |
| `roche2013_400_SI.pdf` | Roche et al. chemical-shift tables |
| `ahmed2021_SAXS_fit.dat` | Ahmed et al. SAXS data |
| `SESCA_Map_DSSP-T.dat` | SESCA basis set |
| `Dreier2025_AcWT_pH6_5_original.txt` and `Dreier2025_AcWT_pH5_5_original.txt` | Experimental CD spectra |

1. Run `python -m aa03_wt_validation.parse_roche_experiment` to extract chemical shifts and generate `$EXP/Roche2013_AcWT.str`.
2. Process that file with CheSPI. Save the numeric output as `$EXP/raw_populations_Roche2013_AcWT_chespi.txt` with columns for residue, extended structure, helix, turn and coil, in that order.
3. Point `SPARTA_DIR` to the installation containing `bin/SPARTA+.static.linux9` and `PEPSI_SAXS` to the executable. Use absolute paths because the predictors run in working subdirectories.

```bash
export SPARTA_DIR=/path/to/SPARTA+
export PEPSI_SAXS=/path/to/Pepsi-SAXS
python -m aa03_wt_validation.calculate_forward_observables
python -m aa03_wt_validation.compare_observables
```

The predictions and paired comparisons are under `experimental_validation/data/calculated/`. If you already have a matching `WT_forward_observables_100-400ns.npz`, place it there and run the comparison command after preparing the experimental inputs.

### Replica exchange statistics

For existing results, read `observables/replica_exchange/` in the companion dataset. To reconstruct the exchange history, use a separate input root containing the original logs, EDR segments and state ladders. Each `local_path` in the [source manifest](aa02_rest3/source_manifest.json) is relative to the `replica_exchange/` directory under that root.

```bash
python -m pip install pyedr mda-xdrlib
ASYN_DATA=/path/to/exchange-input-root python -m aa02_rest3.exchange_statistics
```

The script checks source sizes and SHA-256 hashes before reconstructing the walkers. See `replica_exchange/summary.csv` and the per-construct `adjacent_pair_statistics.csv`. Pairwise acceptance is the number of accepted swaps divided by the number of attempts for that adjacent pair.

## Multichain analysis

The following workflows read existing trajectories with the [CG reader](cg08_model_assembly/trajectory.py). They use the masses in `cg/chains/` and run in the core analysis environment. The slab, cube and contact workflows can run independently.

### Sequence properties and slab density profiles

```bash
python -m cg08_model_assembly.residue_properties
python -m cg09_slab_phase_behavior.density_profiles
python -m cg09_slab_phase_behavior.critical_temperature
```

Sequence tables are under `sequence_properties/`. To check a single temperature, run `python -m cg09_slab_phase_behavior.density_profiles 310`. The combined analysis reads `phase_behavior/T/regions.csv` for all ten temperatures from 290 to 380 K in 10 K increments.

Slab profiles cover (500, 3000] ns in five 500 ns blocks. Inspect the construct-specific status files for the coexistence checks. The regional fit uses 290–360 K and an exponent of 0.325. Its output, `phase_behavior/exploratory_regional_fit.csv`, estimates the equilibrium critical temperature by extrapolation. Stable coexistence remains unconfirmed. The 370 and 380 K profiles are excluded from the fit. In Fig. 6g the 310 K mean central density (|z| < 5 nm) is divided by the mean outer density (|z| > 50 nm). The paired jackknife omits one 500 ns block at a time from both regions. See `phase_behavior/density_ratio_310K.csv`.

### Cube transport at 310 K

```bash
python -m cg10_viscosity.cube_transport
python -m cg10_viscosity.zero_shear_viscosity
```

For a single construct, append its name, for example `7-140`, to both commands. Run them in order. The first command invokes the CG11 MSD functions and computes the Green–Kubo integral. The second reads the integral for a consistency check, estimates viscosity and evaluates sensitivity to pressure sampling.

Check `transport/K/MSD.csv`, `green-kubo.csv`, `summary.json` and `viscosity-methods.json`. The analysis covers 1,000–2,500 ns. The diffusion coefficient is one sixth of the fitted MSD slope. Interpret the transport estimates at the density specified in each construct’s `target.json`. To recover the original diffusion fits directly, use the [archived numerical tables](#refit-the-original-numerical-tables).

### Chain contacts at 310 K

```bash
python -m cg12_contacts_310k.sample_contacts
python -m cg12_contacts_310k.regional_probabilities
```

Run both commands when switching from the earlier central-region analysis. The sampler reads the 310 K slab for each construct and includes all 100 chains in every frame, including chains with zero contacts. The contact window covers 501–3000 ns. A contact requires a minimum-image bead distance of at most 0.85 nm. Intrachain pairs must be separated by at least three sequence positions. The common range requires both sites in residues 41–140.

Each interchain contact contributes one endpoint to each chain. A residue-pair probability uses all 2,500 × 100 × 99 ordered chain pairs. For a range of length L, the interchain mean averages over L² residue pairs. The intrachain mean uses (L − 2)(L − 3)/2 eligible unordered pairs per chain. Standard errors use the sample standard deviation of five consecutive 500 ns block means divided by √5. The blocks come from one trajectory per construct.

The following files are in `interchain_contacts/` under the output directory.

| Figure | Output | Contents |
|---|---|---|
| 7a–d | `<construct>.npz` | Each row of `samples` gives time in ns, chain ID, mass-weighted radius of gyration in nm, intrachain count and interchain count. The aligned `shared` and `shared_intra` arrays give common-range interchain and intrachain counts. |
| 7e–f, S20 | `*_types.csv`, `summary.csv`, `intrachain_summary.csv` | Residue-class endpoint counts, interchain and intrachain means. In the summary tables, probabilities are percentages and their SEMs are in percentage points. |
| 7g, S21 | `contact_map` in the NPZ, `*_profile.csv`, `*_minus_WT_pp.csv` | Maps are fractions. Difference matrices are in percentage points. Profiles sum contacts over partner sites per directed chain pair. Differences use only sites shared with full length on both chains. Missing residues are NaN. |
| 7h, S22–S23 | `regions.csv`, `delta.csv`, `classes.csv` | Regional mean percentages, changes relative to full length in percentage points and the residue-class breakdown of the three largest absolute regional changes per truncation. Each symmetric pair is ranked once. |

Residue classes are charged (C), polar (P), hydrophobic (H), aromatic (A) and other (O). See [the sampler](cg12_contacts_310k/sample_contacts.py) for the class assignments.

## Simulation setup

This section is optional. The simulations require additional source files and software. Use separate working directories for new runs.

### All-atom REST3 topology preparation

The original simulations used a99SB-disp, GROMACS 2022.6 and PLUMED 2.9.0. The production protocol used 300 K thermostats, a 2 fs time step and exchange attempts every 1,000 steps. The initial PED conformer, capping templates and full solvated systems are external inputs.

Start with a fully expanded GROMACS topology. This example marks the full-length solute and prepares the first Hamiltonian in an isolated directory. Set the input path to your processed topology.

```bash
work=$(mktemp -d)
cp aa02_rest3/gennewtop.sh aa02_rest3/partial_tempering.sh "$work/"
python -m aa01_system_setup.mark_rest3_hot_atoms \
  --input /path/to/processed.top --output "$work/marked.top" \
  --expected-hot-atoms 2021 --report "$work/marking.json"
(cd "$work" && bash gennewtop.sh 1.0 1.0 marked.top replica_00.top)
```

The expected counts are 2,021 for 1–140, 1,917 for 7–140 and 1,425 for 41–140. For each additional state, use its `lambda_pp` and `kappa` values from the [REST3 ladder](aa02_rest3/rest3_ladder.tsv) as the first two arguments. Give each state a distinct output filename. The shell script writes intermediate files in its working directory.

### Coarse-grained system preparation and production

Use a dedicated CUDA environment. The study used OpenABC 1.0.9, OpenMM 8.6.1, MDTraj 1.11.1, NumPy 2.4.6 and SciPy 1.17.1. Inspect the available arguments without starting a simulation.

```bash
python -m cg08_model_assembly.multichain_assembly --help
python -m cg09_slab_phase_behavior.slab_simulation --help
python -m cg10_viscosity.cube_simulation --help
```

The commands below include **new GPU simulations**. Use the original K10 results under `cluster/assignments/` and `cluster/representatives/` in the selected output tree. The assembly step checks for 7,501 frames across ten clusters for each construct.

1. Assemble the 100-chain systems and compress them at 150 K. Use a dedicated slab root for the fixed geometry.

```bash
slab="$ASYN_OUTPUT/cg_simulation/fixed-15x15x150"
python -m cg08_model_assembly.multichain_assembly --output-root "$slab"
for k in 1-140 7-140 41-140
do
  python -m cg09_slab_phase_behavior.slab_simulation "$k" \
    --stage npt --duration 200 --output-root "$slab"
done
```

2. Inspect each `runs/K/npt/check-200.json` and matching `final.npz`. Record the accepted common duration in ns as an integer in `$slab/npt.accepted` only after checking all three compression runs. The warm-up and cube drivers verify that this duration matches the saved state.

3. Run the slab warm-up and production stages. The example uses the full-length construct at 310 K. Repeat for the desired constructs and temperatures.

```bash
k=1-140
t=310
python -m cg09_slab_phase_behavior.slab_simulation "$k" \
  --stage warm --duration 150 --temperature "$t" \
  --output-root "$slab" --slab-box 15 15 150
python -m cg09_slab_phase_behavior.slab_simulation "$k" \
  --stage production --duration 3000 --temperature "$t" --output-root "$slab"
```

4. For the separate 310 K cube, supply the original construct-specific `cg/cube/K/310K/target.json` under `ASYN_DATA`. Inspect the target before starting equilibration and production.

```bash
python -m cg10_viscosity.cube_simulation "$k" target --slab-root "$slab"
python -m cg10_viscosity.cube_simulation "$k" equil --slab-root "$slab"
python -m cg10_viscosity.cube_simulation "$k" production --slab-root "$slab"
```

The cube driver uses 100 ns of equilibration and 2,500 ns of production. It writes under `cg_simulation/runs/cube/`. Production drivers write restart segments. The analysis modules expect the consolidated files described in [Companion data](#companion-data).
