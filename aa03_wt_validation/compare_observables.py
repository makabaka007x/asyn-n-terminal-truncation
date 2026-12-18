"""Compare the prespecified unreweighted physical-state ensemble with public data."""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from aa01_system_setup.constructs import DT, FIRST, LAST, NFRAMES
from settings import OUTPUT

BASE = OUTPUT / "experimental_validation"
BASIC = OUTPUT / "basic"


from aa04_conformation.secondary_structure import block_sem

CALC = BASE / "data/calculated"
EXP = BASE / "data/experimental"
f = np.load(CALC / "WT_forward_observables_100-400ns.npz")
time = f["time_ns"]
if len(time) != NFRAMES or not np.allclose(time, np.arange(FIRST, LAST + 1) * DT):
    raise ValueError("Forward-frame mapping")
blocks = [
    (time >= a) & (time < (a + 50) if a < 350 else time <= 400)
    for a in range(100, 400, 50)
]


def mean_sem(a):
    a = np.asarray(a)
    means = np.asarray([np.nanmean(a[m], axis=0) for m in blocks])
    return np.nanmean(a, axis=0), np.nanstd(means, axis=0, ddof=1) / np.sqrt(6)


# CHEMICAL SHIFTS: per-residue residuals.
ex = pd.read_csv(EXP / "Roche2013_AcWT_1bar_chemical_shifts.csv")
summary = []
joined = []
for atom in ("N", "CA", "CB", "C", "HN"):
    j = list(f["atoms"]).index(atom)
    # Some residues lack this atom or have no forward prediction.
    # Leave these columns missing in the output tables.
    shifts = f["shifts"][:, :, j]
    valid = np.isfinite(shifts).any(axis=0)
    mean, sem, sigma = np.full((3, shifts.shape[1]), np.nan, dtype=shifts.dtype)
    mean[valid], sem[valid] = mean_sem(np.ascontiguousarray(shifts[:, valid]))
    std = f["predictor_sigma"][:, :, j]
    has_sigma = np.isfinite(std).any(axis=0)
    sigma[has_sigma] = np.nanmedian(std[:, has_sigma], axis=0)
    sub = ex[ex.atom == atom].copy()
    res = sub.residue.to_numpy() - 1
    sub["calculated_ppm"] = mean[res]
    sub["block_sem_ppm"] = sem[res]
    sub["SPARTA_sigma_ppm"] = sigma[res]
    sub["included"] = np.isfinite(sub.calculated_ppm)
    sub["residual_ppm"] = sub.calculated_ppm - sub.experimental_ppm
    sub.to_csv(CALC / f"chemical_shifts_{atom}_paired.csv", index=False)
    joined.append(sub)
    s = sub[sub.included]
    x = s.experimental_ppm.to_numpy()
    y = s.calculated_ppm.to_numpy()
    residual = y - x
    record = dict(
        atom=atom,
        n_pairs=len(s),
        pearson_r=float(pearsonr(x, y).statistic),
        rmse_ppm=float(np.sqrt(np.mean(residual**2))),
        mae_ppm=float(np.mean(abs(residual))),
        bias_ppm=float(np.mean(residual)),
        n_missing_prediction=int((~sub.included).sum()),
    )
    summary.append(record)
pd.concat(joined).to_csv(CALC / "chemical_shifts_all_atoms_paired.csv", index=False)
pd.DataFrame(summary).to_csv(CALC / "chemical_shift_agreement.csv", index=False)
# Residue DSSP and NMR-inferred CheSPI E/H populations: definitions differ.
raw = np.load(BASIC / "data/secondary_structure/1-140_assignments_0-400ns.npz")
codes = raw["codes"][FIRST:]
resids = raw["biological_residues"]
if not np.array_equal(resids, np.arange(1, 141)):
    raise ValueError("DSSP biological map")
ss = {
    kind: np.isin(codes, states).astype(float)
    for kind, states in [("beta", ["E", "B"]), ("helix", ["H", "G", "I"])]
}
a = np.loadtxt(EXP / "raw_populations_Roche2013_AcWT_chespi.txt")
nmr = pd.DataFrame(a, columns=["residue", "extended_beta", "helix", "turn", "coil"])
nmr.residue = nmr.residue.astype(int)
# Require an actually observed shift at the residue before showing experimental inference.
observed = set(ex.residue)
nmr["has_measured_shift"] = nmr.residue.isin(observed)
nmr.loc[~nmr.has_measured_shift, ["extended_beta", "helix", "turn", "coil"]] = np.nan
nmr.to_csv(EXP / "Roche2013_CheSPI_populations.csv", index=False)
secondary_summary = []
gap_records = []
for kind in ["beta", "helix"]:
    mean, sem = mean_sem(ss[kind])
    nm = "extended_beta" if kind == "beta" else kind
    d = pd.DataFrame(
        dict(residue=resids, simulation_occupancy=mean, simulation_50ns_block_sem=sem)
    ).merge(nmr[["residue", nm, "has_measured_shift"]], on="residue", how="left")
    d.to_csv(CALC / f"residue_{kind}_DSSP_vs_NMR_CheSPI.csv", index=False)
    # Global inferred means over the same measured residues, with no invented experimental SEM.
    valid = np.isfinite(d[nm])
    ridx = np.flatnonzero(valid)
    sv = ss[kind][:, ridx].mean(1) * 100
    est, _ = block_sem(time, sv, 100, 400, block_ns=50.0)
    secondary_summary.extend(
        [
            dict(
                state=kind,
                source="Simulation (matched residues)",
                mean_percent=est["mean"],
                sem_percent=est["block_sem"],
                n_residues=len(ridx),
                definition="DSSP E+B" if kind == "beta" else "DSSP H+G+I",
            ),
            dict(
                state=kind,
                source="NMR-derived (CheSPI)",
                mean_percent=float(d.loc[valid, nm].mean() * 100),
                sem_percent=np.nan,
                n_residues=len(ridx),
                definition="CheSPI extended beta local conformations"
                if kind == "beta"
                else "CheSPI helix population",
            ),
        ]
    )
pd.DataFrame(secondary_summary).to_csv(
    CALC / "secondary_content_matched_residues.csv", index=False
)
# SAXS: use unrefined physical-state ensemble and only fit one global intensity scale.
exp = np.loadtxt(EXP / "ahmed2021_SAXS_fit.dat")
q, ie, se = exp[:, :3].T
if not np.all(se > 0):
    raise ValueError("Nonpositive SAXS uncertainty")
qs = f["q_A_inv"]
profiles = f["saxs"]
mu, sem = mean_sem(profiles)
mask = (q >= max(0.01, qs.min())) & (q <= 0.25)
qx = q[mask]
xcalc = np.interp(qx, qs, mu)
ye = ie[mask]
err = se[mask]
if not np.all(np.diff(qs) > 0):
    raise ValueError("SAXS q must increase")
if not np.all((ye > 0) & (xcalc > 0)):
    raise ValueError("Nonpositive SAXS intensity")
scale = float(np.sum(xcalc * ye / err**2) / np.sum(xcalc * xcalc / err**2))
pred = xcalc * scale
residual = (pred - ye) / err
chi = float(np.sum(residual**2) / (len(qx) - 1))
gmean = np.interp(qx, qs, sem) * scale
sx = pd.DataFrame(
    dict(
        q_A_inv=qx,
        experimental_I=ye,
        experimental_sigma=err,
        calculated_I=pred,
        calculated_block_sem=gmean,
        standardized_residual=residual,
    )
)
sx.to_csv(CALC / "SAXS_WT_vs_Ahmed2021.csv", index=False)
# SESCA default DSSP-T spectrum: linear forward model, all selected DSSP frames.
basis_path = EXP / "SESCA_Map_DSSP-T.dat"
basis = np.loadtxt(basis_path)
basis = basis[(basis[:, 0] >= 180) & (basis[:, 0] <= 250)]
frac = np.column_stack(
    [
        np.isin(codes, ["H", "G", "I"]).mean(1),
        (codes == "E").mean(1),
        np.isin(codes, ["0", "C", "S", "T", "B"]).mean(1),
    ]
)
if not np.allclose(frac.sum(1), 1):
    raise ValueError("SESCA composition sum")
cd = frac @ basis[:, 1:].T
cm, ce = mean_sem(cd)
cdtab = pd.DataFrame(
    dict(wavelength_nm=basis[:, 0], calculated_kMRE=cm, block_sem_kMRE=ce)
)
cdtab.sort_values("wavelength_nm").to_csv(
    CALC / "CD_SESCA_DSSP-T_prediction.csv", index=False
)

c = pd.read_csv(BASE / "data/calculated/CD_SESCA_DSSP-T_prediction.csv")
grid = np.arange(200.0, 250.01, 0.2)
mu = np.interp(grid, c.wavelength_nm, c.calculated_kMRE)
err = np.interp(grid, c.wavelength_nm, c.block_sem_kMRE)
# RMS-amplitude normalization over the common wavelength range; no baseline correction.
scale = np.sqrt(np.mean(mu**2))
sim = mu / scale
rows = []
for ph in ("6_5", "5_5"):
    a = np.loadtxt(BASE / f"data/experimental/Dreier2025_AcWT_pH{ph}_original.txt")
    order = np.argsort(a[:, 0])
    a = a[order]
    v = np.interp(grid, a[:, 0], a[:, 1])
    norm = np.sqrt(np.mean(v**2))
    curve = v / norm
    for wl, vv, nn, ss, se in zip(grid, v, curve, sim, err / scale):
        rows.append(
            dict(
                pH=float(ph.replace("_", ".")),
                wavelength_nm=wl,
                raw_instrument_column2=vv,
                experimental_normalized_CD=nn,
                simulation_normalized_CD=ss,
                simulation_normalized_50ns_block_sem=se,
            )
        )
out = BASE / "data/calculated/CD_shape_comparison.csv"
pd.DataFrame(rows).to_csv(out, index=False)
