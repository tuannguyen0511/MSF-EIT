# Detached and displaced electrodes

Code and aggregate results for the paper *Estimating electrode angles from a
single reference frame in electrical impedance tomography with displaced and
detached electrodes*. The base models (MSF-FA, B2-FA) come from the code in the
rest of this repository. The folders keep the names used during the work,
because the scripts find each other by relative path.

| Folder | Contents | Paper |
|---|---|---|
| `part_A_checks/` | Low-rank operator update, chance levels on the limb phantom, equivalence at two detached electrodes, complete electrode model | supplementary tables S8 and S16 to S18 |
| `part_B_tank/` | Saline tank with fixed electrodes and disconnected leads; `runtime/` runs GN, B2-FA and MSF-FA for any fault set | section 3.3, values of figure S2 |
| `part_C_newtest/` | Python generator of the limb-like cases, second F2 test set, displaced electrodes without retraining | table S1 |
| `part_D_geometry/` | Training with displaced electrodes: MSF-geo, MSF-nom, B2-geo, B2-nom, ZF | supplement, section on images with displaced electrodes |
| `part_E_selfcal/` | Estimation of the electrode angles (ridge and model-based), estimation test | sections 3.1, 3.3 and 3.4, table 4, tables S2, S6 and S9 |
| `part_F_tankshift/` | Saline tank with electrodes displaced by stated distances | section 3.3, table 3, figure 4, tables S7 and S14 |
| `part_G_corrshift/` | Neighbouring electrodes displaced together, without retraining | sections 3.2 and 3.4, tables S5 and S10 |
| `part_H_checks/` | Assumption test (rotation, ellipses, fat layers, noise), joint estimate of angles and conductivity, network ZF-ref | sections 3.1, 3.2 and 3.4, tables S3 and S11 |
| `part_I_refnets/` | Networks that also read the reference voltages (B2-nom-ref, B2-geo-ref), reference-voltage test, their images of the tank | sections 3.4 and 3.5, figure 5, tables S12, S13 and S15 |
| `part_J_fat/` | Ridge estimator fitted with an outer layer of low conductivity, layer test | sections 2.5 and 3.2, table S4 |
| `part_K_phantom/` | Angle estimators applied to the lymphedema limb phantom, consistency checks, reciprocity errors | sections 2.9 and 3.6, table S19 |
| `part_L_layershape/` | Layers thickest on one, two or three sides, with the estimators of part J; hidden and visible part of the tank errors | sections 2.5, 3.2 and 3.3, tables 3 and S20 |
| `paper_figures/` | `figures.py`: figures 1 to 5 and S3 | |

The estimators are in `part_E_selfcal/code/base.py`: `Est.ridge`, `Est.model`
and `disk_log`, the voltages of a homogeneous disk with point electrodes. The
Jacobian for any electrode angles is `Ops.Jac` in `part_D_geometry/code/ops.py`.

## Requirements

The `requirements.txt` of the repository. The results were computed with Python
3.11.9, NumPy 2.4.6, SciPy 1.17.1 and PyTorch 2.11.0 (CUDA 12.8) on Windows 11
with an NVIDIA GeForce RTX 5090. Parts C to L need a CUDA GPU, except
`gen.py`, `evalc_cpu.py`, `agg_cpu.py` and the scripts listed next. `Ops` in
part D and `evalc.py` read `ref/j2c2_info.mat` of this repository from GitHub;
the test scripts of part I read the local copy.

## What runs without data or weights

Run from this folder:

```bash
python part_F_tankshift/code/paper_values.py       # numbers of the displaced tank from the result tables
python paper_figures/figures.py fig1 fig2 fig3 fig4 fig5 examples
cd part_C_newtest && python gen.py 40              # 40 new F2 cases, with a check against EIDORS voltages
```

Figures are written to `paper_figures/out/`. Panel (c) of figure 2 needs the
per-case scores of part E and is left empty without them.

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
   `example_e.py` makes the data of figure S3.
4. `part_F_tankshift/code`: `python analyse_f.py`, `python images_msf.py`,
   `python sens_spacing.py`. `qc*.py` are the quality checks made before any
   angle was estimated, `sign_check.py` the check of the direction convention.
5. `part_G_corrshift/code`: `python gen_g.py gate` (needs the output of
   `gen_e.py`), `python gen_g.py test`, `python test_g.py test`, `python agg_g.py`.
6. `part_H_checks/code`: `python gen_h.py test`, `python train_h.py` (network
   ZF-ref, three seeds), `python tune_joint.py` (constants of the joint
   estimator; the chosen values are in `joint_constants.json`),
   `python test_h.py test`, `python agg_h.py`, `python tank_h.py`.
7. `part_I_refnets/code`: `python gen_i.py test`, `python train_i.py` (needs the
   training arrays of part D), `python test_i.py test`, `python agg_i.py`,
   `python tank_i.py`, `python agg_tank_i.py`.
8. `part_J_fat/code`: `python gen_j.py train`, `python gen_j.py val`,
   `python gen_j.py test` (needs the training arrays of part D),
   `python fit_j.py` (ridge constant), `python test_j.py test`,
   `python agg_j.py`, `python tank_j.py`. The first run used the scene, fault
   and noise seeds of the part I test by mistake. The test was repeated with
   unused seeds and nothing else changed; `results/` is the repeated test, used
   in the paper, and `results_seed20261701/` the first run. `python visible_j.py` and
   `python tank_visible_j.py` give the errors after the rotation and the two
   crowding modes are removed from the estimates (post hoc).
9. `part_K_phantom/code`: `python run_k.py`, `python posthoc_k.py`,
   `python tank_reciprocity.py`. They need the phantom voltages
   (`part_K_phantom/data/Phantom.xlsx`, not included) and the training arrays of
   part D.
10. `part_L_layershape/code`: `python layershape.py gate`,
   `python layershape.py gen`, `python layershape.py test 0 1` (or several
   shards, for example `test 0 4` to `test 3 4`), `python layershape.py agg`.
   Needs the training arrays of parts D and J. `python tank_limit.py` needs the
   tank recordings of part F.

`run_all.py`, `run_e.py` and the test scripts of parts G to I use Windows calls to keep the computer awake.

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
  `part_B_tank/data/`, `part_F_tankshift/data/`, `part_A_checks/run/lymph/` and
  `part_K_phantom/data/`.
- Simulated data and per-case scores: regenerate with the steps above.
- The analysis plans.

A few comments, messages and paths were edited for this release. The
computations are unchanged. `SHA256SUMS.txt` covers the files of this folder.
