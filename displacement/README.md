# Detached and displaced electrodes

Code and aggregate results for the paper *Limb electrical impedance tomography
with detached and displaced electrodes: estimating the electrode angles from
the reference frame*. The base models (MSF-FA, B2-FA) come from the code in the
rest of this repository. The folders keep the names used during the work,
because the scripts find each other by relative path.

| Folder | Contents | Paper |
|---|---|---|
| `part_A_checks/` | Low-rank operator update, chance levels on the limb phantom, equivalence at two detached electrodes, complete electrode model | supplementary tables S1, S3 to S6, S13, S14 |
| `part_B_tank/` | Saline tank with fixed electrodes and disconnected leads; `runtime/` runs GN, B2-FA and MSF-FA for any fault set | section 3.5, table S2, values of figure S7 |
| `part_C_newtest/` | Python generator of the F2 cases, second F2 test set, displaced electrodes without retraining | table 3, tables S8 and S9 |
| `part_D_geometry/` | Training with displaced electrodes: MSF-geo, MSF-nom, B2-geo, B2-nom, ZF | section 3.2 |
| `part_E_selfcal/` | Estimation of the electrode angles (ridge and model-based) and image quality with the estimates | sections 3.3 to 3.5, tables 4 to 6, S10 and S11 |
| `part_F_tankshift/` | Saline tank with electrodes displaced by stated distances | section 3.5, figure 7, tables S18 and S19 |
| `paper_figures/` | `figs_simulation.py` (figures 1, 4, 5, 6), `fig_tank_displacement.py` (figure 7) | |

The estimators are in `part_E_selfcal/code/base.py`: `Est.ridge`, `Est.model`
and `disk_log`, the voltages of a homogeneous disk with point electrodes. The
Jacobian for any electrode angles is `Ops.Jac` in `part_D_geometry/code/ops.py`.

## Requirements

The `requirements.txt` of the repository. The results were computed with Python
3.11.9, NumPy 2.4.6, SciPy 1.17.1 and PyTorch 2.11.0 (CUDA 12.8) on Windows 11
with an NVIDIA GeForce RTX 5090. Parts C to F need a CUDA GPU, except
`gen.py`, `evalc_cpu.py`, `agg_cpu.py` and the scripts listed next. `Ops` in
part D and `evalc.py` read `ref/j2c2_info.mat` of this repository from GitHub.

## What runs without data or weights

Run from this folder:

```bash
python part_F_tankshift/code/paper_values.py       # numbers of section 3.5 from the result tables
python paper_figures/fig_tank_displacement.py      # figure 7
python paper_figures/figs_simulation.py fig1 fig6  # figures 1 and 6
cd part_C_newtest && python gen.py 40              # 40 new F2 cases, with a check against EIDORS voltages
```

Figures are written to `paper_figures/out/`.

## Full sequence

The steps below need the weights of MSF-FA and B2-FA (seeds 42 to 44) in
`part_B_tank/checkpoints/`; their SHA-256 values are in `selection.json`.

1. `part_C_newtest`: `python gen.py 10000`, `python evalc.py c1 0 5000`,
   `python evalc.py c1 5000 10000`, `python agg.py c1`. For the displaced
   cases: `python evalc.py c2 0 1000`, `python evalc.py c2 1000 2000`,
   `python agg.py c2`. `python evalc_cpu.py c2 0 300` gives the reference
   values that a check in step 2 compares with.
2. `part_D_geometry/code`: `python run_all.py` makes the data, checks the code,
   trains the 15 networks, scores the test set once and writes the summary. It
   asks for confirmation first and continues after an interruption. The checks
   need the files of step 1. Training took
   about 7 hours. `PARTD_TINY=1` gives a small trial.
3. `part_E_selfcal/code`: `python gen_e.py`, then `python run_e.py` (test, tank,
   summary). `dev*.py` hold the choice of the constants on validation data.
   `example_e.py` makes the data of figure 6.
4. `part_F_tankshift/code`: `python analyse_f.py`, `python images_msf.py`,
   `python sens_spacing.py`. `qc*.py` are the quality checks made before any
   angle was estimated, `sign_check.py` the check of the direction convention.

`run_all.py` and `run_e.py` use Windows calls to keep the computer awake.

## Tank with displaced electrodes

`part_F_tankshift/states.csv` lists the 46 states. `stated_angles.csv` gives the
displacement of each electrode (`+`: towards the higher electrode number,
clockwise). The distances were stated from the spacers used and not measured
independently; the standard deviation of 10 % is an assumption. The first
recording of batch A and seven states of batch B failed the quality checks; they
were repeated, and the failed recordings are not used in the analysis.
In `results/`, angles follow the convention of the code, in which the electrode
angle decreases with the electrode number, so their sign is opposite to that in
the paper.

## Not included

- Measurements of the saline tank and the limb phantom, and trained weights:
  available from the corresponding authors on reasonable request. Scripts that
  read them stop with a missing-file error. Expected places are
  `part_B_tank/data/`, `part_F_tankshift/data/` and `part_A_checks/run/lymph/`.
- Simulated data and per-case scores: regenerate with the steps above.
- The analysis plans.

A few comments, messages and paths were edited for this release. The
computations are unchanged. `SHA256SUMS.txt` covers the files of this folder.
