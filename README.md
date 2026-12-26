# MSF-EIT: fault-aware learned EIT with arbitrary failed electrodes

Code for a 16-electrode electrical impedance tomography (EIT) study of
reconstruction when one or two electrodes fail. **MSF** is a set-based network:
each of the 208 adjacent-drive measurements is one token, and the image is
decoded as a continuous field. With fault-aware fine-tuning (**MSF-FA**), the
only fault information the network receives is a 208-entry Boolean mask, so one
network serves every fault set. It is compared with a one-step Gauss-Newton (GN)
reconstruction on the remaining rows (B0-rows) and a GN-image U-Net refiner (B2,
B2-FA). Evaluation covers two simulated domains (F1, F2), two public phantom
datasets (KIT4, Deng) and a lymphedema limb phantom.

The folder [`displacement/`](displacement/README.md) holds the later work on displaced
electrodes: estimation of the electrode angles from the reference frame, networks
trained with displaced electrodes, and the saline-tank measurements. The KIT4 and
Deng evaluations below belong to an earlier stage and are not part of that paper.

The repository holds code and aggregate results only. It contains no
measurement data, no simulated training or test sets and no trained weights
(see [Data availability](#data-availability)).

## Repository layout

The folder tree mirrors the original project root, because the frozen pipeline
reads files by project-relative paths and checks their SHA-256 (see
[Frozen pipeline](#frozen-pipeline)).

| Path | Contents |
|---|---|
| `displacement/` | Detached and displaced electrodes: code and result tables, with its own README |
| `examples/quickstart.py` | Runs MSF with a fault mask on CPU; needs no data |
| `msf/` | MSF model, data loading and V1 voltage scaling, baselines (B2 U-Net, GN projector), trainer, metrics |
| `code/` | Simulation and data preparation (MATLAB/EIDORS and Python), GN operator export, base-model training drivers |
| `reports/_PILOT_S2/` | Intact fine-tuning with a support-map head (MSF, B2) |
| `reports/_PILOT_S3/` | Fault sets, masked MSF, reduced-row GN operators and fault-aware fine-tuning (MSF-FA, B2-FA) |
| `reports/_FINAL/E_P0_CODE_V2/` | Preparation of the evaluation grid (fault pairs per case) |
| `reports/_FINAL/E3_RESTART_CODE/` | Replication of fine-tuning with seeds 43 and 44 |
| `reports/_FINAL/EVAL_CODE_V3_HF3/` | Final evaluation: E1 (simulation test), E2 (real data), M1-M5 (cost, SNR, position) |
| `results/`, other `reports/_*` folders | Earlier-stage runners that the final code imports or re-executes |
| `reports/_FINAL/EVAL/**/` | Aggregate result tables (CSV/JSON) used for the figures |
| `reports/_PAPER/` | Figure and table scripts, generated tables (CSV + LaTeX), provenance of each item |
| `ref/`, `scalers/` | 208-channel protocol, j2c2 geometry, GN pixel operator, V1 voltage scaler |

## Installation

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
```

Python 3.10 or newer. A CUDA GPU is optional for the quick start and the
figures. The MATLAB parts need MATLAB with EIDORS 3.12 (`mk_common_model('j2c2',16)`).

## Quick start

```bash
python examples/quickstart.py                 # electrode 1 failed: 52 of 208 channels removed
python examples/quickstart.py --faults 1 9    # two failed electrodes: 96 removed
```

The script builds the locked MSF architecture (7.3 M parameters), derives the
fault mask from `ref/protocol_adj208.npz` with the same `fault_sets()` used in
training, and checks that values on removed channels do not change the output
image. With random weights the image is not a reconstruction.

## Reproducing the figures and tables

```bash
python reports/_PAPER/scripts/fig1_fault_masks.py
python reports/_PAPER/scripts/fig2_e1_dmask_vs_faults.py
python reports/_PAPER/scripts/fig3_t3_t4_forest.py
python reports/_PAPER/scripts/fig4_m4_electrode_position.py
python reports/_PAPER/scripts/fig5_e2_real_data.py
python reports/_PAPER/scripts/fig7_m3_snr.py
python reports/_PAPER/scripts/fig8_cost.py
python reports/_PAPER/scripts/make_tables.py
```

Each script reads the aggregate CSVs under `reports/_FINAL/EVAL/` and writes to
`reports/_PAPER/figures` or `reports/_PAPER/tables`, together with the plotted
values (`source_data`) and the SHA-256 of every input (`provenance`). Two
tables are shipped as outputs only: Table 1 (study design summary, checked
against internal records) and Table 4, whose CNR medians need per-case
real-data rows that are not distributed. Without those rows `make_tables.py`
keeps the shipped `Tab4_E2_real` unchanged. Figure 6 (example reconstructions)
is not included.

## Pipeline

| Step | Files |
|---|---|
| 1. Geometry and protocol | `code/p01_j2c2_info.m` → `ref/j2c2_info.*`, `ref/protocol_adj208.npz` |
| 2. GN operator (one-step, HPF prior) | `code/p02b_export_R.m` → `ref/R_gn_hpf.npz`; Laplace variant `code/p02c_export_R_lap.m` |
| 3. Simulation F2 (bone, background, inclusions; fine FEM mesh) | `code/run_F2.m`, `code/gen_F2_sample.m`, `code/f2_build_fine_mesh.m`, `code/f2_set_electrodes.m` |
| 4. Conversion to NPZ shards | `code/p03_convert_F1.py`, `code/p03b_convert_F2.py`; real data `code/p02_convert_real.py` (KIT4, Deng), `code/p02c_convert_lymph.py` |
| 5. V1 voltage scaling (fit on clean simulation train rows only) | `code/p06_voltage_scale_v1.py` → `scalers/V1_C_F1F2_50.npz` |
| 6. Base training (F1 ∪ F2, 50/50) | `msf/train.py`, `reports/_MSF_T_T1b_impl/train_msft.py`, drivers `code/director2511/r1r2_train.py` (MSF), `code/director2711/b2_retrain.py` (B2) |
| 7. Intact fine-tuning, seed 42 | `reports/_PILOT_S2/pilot_runner.py`, `reports/_PILOT_S2/pilot_S2_full_launcher.py` |
| 8. Fault sets and reduced-row GN (B0-rows) | `reports/_PILOT_S3/pilot_s3_p0.py`, `reports/_PILOT_S3/P0b_HF3/` (EIDORS export) |
| 9. Fault-aware fine-tuning, seed 42 | `reports/_PILOT_S3/S3_1_HF2/pilot_s3_1_hf2.py`, `reports/_PILOT_S3/FULL/pilot_s3_full_launcher.py` |
| 10. Seeds 43 and 44 | `reports/_FINAL/E3_RESTART_CODE/final_e3.py` |
| 11. Evaluation | `reports/_FINAL/EVAL_CODE_V3_HF3/eval_supervisor.py` → `eval_pipeline.py` → `final_e1.py`, `final_e2.py`, `final_m.py` (+ `final_m2_eidors_v3.m`) |
| 12. Figures and tables | `reports/_PAPER/scripts/` |

Fault sets: 16 single-electrode faults and all 120 pairs (137 sets including
the intact case). A failed electrode removes every channel whose drive or
measurement pair touches it: 52 channels for one electrode.

## Frozen pipeline

Steps 6-11 are the exact files that produced the reported results. Their bytes
are unchanged, so the SHA-256 values in `SHA256SUMS.txt` match the hashes
pinned inside the code and in the evaluation registry. Consequences:

* Later stages load earlier ones by path and verify their hashes before use.
  Some stages extract functions from earlier scripts instead of importing them.
* Default paths point to the authors' workstation (for example
  `E:\...\MSF_EIT`, the EIDORS and MATLAB install folders). Most entry points
  take the project root as an argument; MATLAB scripts set paths at the top.
* Hardware and authorization checks are strict (one idle Quadro M6000, signed
  release files written by the project's review step, referred to in the code
  as "Director"). These review records and the preregistration documents are
  not part of this repository, so the frozen runners stop at those checks.
  They are released for inspection and reuse of their functions, not as a
  one-command reproduction.

`examples/quickstart.py` shows how to use the model and the fault-mask path
directly without these checks.

One line was removed later: an outdated remark on the frequency range in the
text report of `msf/metrics.py` (December 2026). No calculation changed. The
hash of the earlier file is still recorded in the evaluation registry
(`E1_config.json`) and in `results/P1_MSF_G/G2b/runner.py`.

## Data availability

| Data | Availability |
|---|---|
| F1 simulation (100,000 j2c2 samples) | Not distributed. Generated with an earlier in-house EIDORS script; `code/p03_convert_F1.py` documents the expected fields. Available from the corresponding author on reasonable request. |
| F2 simulation | Not distributed; regenerate with step 3. |
| KIT4 open 2-D EIT data (cases 1-22) | https://fips.fi/open-datasets/eit-datasets/2d-electrical-impedance-tomography-dataset/ ; cite Hauptmann et al., arXiv:1704.01178 (2017). |
| Deng et al. tank data (79 frames) | Deng et al., *IEEE Transactions on Industrial Electronics* (2026), https://doi.org/10.1109/TIE.2026.3675106 ; request access from the original authors. |
| Lymphedema limb phantom measurements | Not distributed. Available from the corresponding author on reasonable request. |
| Saline-tank measurements | Not distributed. Available from the corresponding authors on reasonable request. |
| Trained weights | Not distributed. Available from the corresponding author on reasonable request. |

## Citation

The releases are archived on Zenodo: https://doi.org/10.5281/zenodo.25628959 (all
versions). Version 1.1.0 added `displacement/part_J_fat/`. Version 1.2.0 adds
`displacement/part_K_phantom/` and `displacement/part_L_layershape/`.
See `CITATION.cff`. Please also cite the KIT4 and Deng datasets if you use them.

## License

MIT (see `LICENSE`). Third-party data keep their own terms.
