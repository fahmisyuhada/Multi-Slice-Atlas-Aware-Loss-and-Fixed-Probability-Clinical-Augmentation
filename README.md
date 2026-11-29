# Mandible Segmentation from CT: Multi-Slice Atlas-Aware Loss (MSA-Loss) and Clinical-Aware Data Augmentation

Code for the paper **"Multi-Slice Atlas-Aware Loss and Fixed-Probability Clinical Augmentation for Mandible Segmentation from CT Images: A Patient-Level Evaluation"** (manuscript under review, *International Journal of Intelligent Engineering and Systems*).

The repository trains a standard 2D U-Net on PDDCA, SegRap and their union with eleven loss functions (the proposed MSA-Loss and ten published losses), with and without augmentation, under a patient-level 60/20/20 protocol. It also contains the scripts that turn the saved runs into the tables of the paper.

> **What the study reports.** Under this protocol MSA-Loss is comparable to, not better than, the simpler losses; see the paper for the numbers and confidence intervals. The repository is meant to let readers re-run and audit that evaluation.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Installation](#2-installation)
3. [Data and patient split](#3-data-and-patient-split)
4. [Experimental protocol](#4-experimental-protocol)
5. [Running the experiments](#5-running-the-experiments)
6. [Evaluation and tables](#6-evaluation-and-tables)
7. [Ablation study](#7-ablation-study)
8. [Output files](#8-output-files)
9. [Known limitations and things to check](#9-known-limitations-and-things-to-check)
10. [Troubleshooting](#10-troubleshooting)
11. [Citation and license](#11-citation-and-license)

---

## 1. Repository layout

Run every script from the repository root (the folder that contains `experiment_runner.py`). Results are written to `../TRAINED_MODEL/`, one level above the repository.

```
.
├── DataLoader/
│   └── DataGenerator_V1_5_2.py     # one patient volume (64 slices) per step; clinical augmentation
├── LossFunction/
│   ├── MSALOSS.py                  # MSA-Loss v1 (context terms inactive, see Section 9)
│   ├── MSALOSS_V2.py               # MSA-Loss v2 (context terms active)  <- loss used for "msa2"
│   └── <one file per competing loss> # Dar2026, Zhu2018, Bcelossfunctions, Chen2024, Peng2023,
│                                     # Li2026anl, Zheng2026, Lei2021, Xu2021, EnsembleLossFunction
├── Models/
│   └── UNET2D_512.py               # 2D U-Net
├── metrics.py                      # dice_fg_only, HD95/ASD helpers
├── split_60_20_20_seed42.json      # patient-level split (train / tune / test per cohort)
│
├── experiment_runner.py            # run_experiment(): train + evaluate one configuration
├── run_multiseed.py                # run many configurations, one process per run
├── run_ablation.py                 # cumulative ablation of the five MSA-Loss groups
│
├── per_patient_dsc.py              # test-set DSC per patient   -> per_patient_dsc.csv
├── surface_metrics.py              # test-set ASD / HD95 per patient -> surface_metrics.csv
├── table_full.py                   # Tables 5 and 6 (mean ± SD over seeds, Gap, collapsed runs)
├── paired_stats.py                 # paired per-patient differences, bootstrap CI, Wilcoxon
├── ablation_table.py               # ablation table (Table 7)
│
├── patch_ensemble.py               # one-time patch for the Ensemble loss (already applied, do not re-run)
└── test_msa_v2.py                  # sanity test of MSA-Loss v2 (run in a notebook)
```

`table3.py`, `table3_full.py`, `table_full_v2.py` and `table_full_v3.py` are earlier versions of `table_full.py`. Use `table_full.py` only.

---

## 2. Installation

Tested environment (the one used for the paper):

| Item | Value |
|---|---|
| GPU | NVIDIA RTX 3080 Ti, 12 GB |
| CPU / RAM | Intel Core i9-12900K, 32 GB |
| Framework | TensorFlow 2.18.1 (Keras 3) |
| Environment name | `tf-gpu` (conda) |

```bash
conda create -n tf-gpu python=3.11 -y        # TODO: confirm the Python version used
conda activate tf-gpu
pip install tensorflow==2.18.1 numpy scipy pandas
pip install -r requirements.txt              # TODO: add the file; it must list the NIfTI reader used by DataLoader
```

Check the GPU:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

A GPU with at least 12 GB of memory is needed for one patient volume (64 slices of 128 × 128) per training step.

---

## 3. Data and patient split

Two public datasets are used. Download them yourself; they are not redistributed here.

| Dataset | Patients used | Notes |
|---|---|---|
| **PDDCA** (MICCAI 2015 Head and Neck Auto-Segmentation Challenge, via TCIA) | 40 | 8 of 48 cases without complete mandible annotation are excluded |
| **SegRap2023** | 120 | only the left and right mandible labels are used |

<!-- TODO: state the folder layout that DataLoader/DataGenerator_V1_5_2.py expects and where to set the data path. -->

Preprocessing (done inside the data generator): reslicing to 64 slices per volume, cropping to the region of interest, resizing to 128 × 128 (linear for images, nearest neighbour for masks), HU clipping to [−200, 1500] and intensity normalisation.

**Patient-level split.** `split_60_20_20_seed42.json` assigns every patient of each cohort to `train`, `tune` or `test` (random seed 42).

| Scenario | Train / Tune / Test |
|---|---|
| `pddca` | 24 / 8 / 8 |
| `segrap` | 72 / 24 / 24 |
| `combined` | 96 / 32 / 32 |

The runner checks that no patient appears in two partitions (`_check_split`). Scans and augmented copies of one patient stay in one partition. The atlas for the shape prior (Section 9) is built from `train` patients only. The `tune` partition is used for early stopping, learning-rate reduction and checkpoint selection. The `test` partition is evaluated once, at the end of each run.

**Keep the JSON file unchanged.** All reported results use this exact split.

---

## 4. Experimental protocol

| Setting | Value |
|---|---|
| Backbone | 2D U-Net, input 128 × 128 × 1, dropout 0.3, 7,759,521 trainable parameters |
| Batch | one patient volume (64 consecutive slices) per step |
| Epochs | up to **300** |
| Optimizer | AdamW, learning rate 2e-4, weight decay 1e-5, gradient clipping 1.0 |
| LR schedule | ReduceLROnPlateau on tuning loss (factor 0.5, patience 8, cooldown 2, minimum 1e-7) |
| Early stopping | monitor `val_dice_fg_only` on the tuning partition, patience **15**, minimum improvement 0.001, best weights restored |
| Threshold | 0.5 |
| Seeds | 42, 123, 2024 (the patient split is always the seed-42 split) |

**Scenarios:** `pddca`, `segrap`, `combined`.

**Protocols**

| Name | Meaning |
|---|---|
| `noaug` | no augmentation; one step per training patient per epoch |
| `aug` | each patient contributes 13 volumes per epoch (the original plus 12 rotations of ±3° and ±5° about the three axes), with the five clinical transformations applied with fixed probabilities |
| `noaug_matched` | no augmentation, with the number of steps per epoch matched to `aug` (defined in the code, not used for the paper tables) |

Because `aug` has 13 times as many steps per epoch, `aug` and `noaug` are not matched in the number of updates. Differences between them cannot be attributed to the transformations alone.

**Loss keys** (`LOSS_NAMES` in `experiment_runner.py`):

| Key | Loss |
|---|---|
| `msa2` | **MSA-Loss v2 (the proposed loss in all reported tables)** |
| `msa` | MSA-Loss v1 (context terms inactive; not reported) |
| `bce_tversky_focal` | BCE + Tversky + Focal |
| `hybrid` | Hybrid loss |
| `frs` | Fuzzy Rough Set loss |
| `csl_ssl` | CSL & SSL |
| `bil` | Body Inside Loss |
| `anl` | Adaptive Noise-Aware Loss |
| `uncertainty` | Uncertainty and Hardness-Weighted Loss |
| `ath` | Attention to Hard Voxels Loss |
| `region_edge` | Combination Region + Edge Loss |
| `ensemble` | Ensemble Loss Function |

The ten MSA-Loss weights are `w1 … w10 = 0.35, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.03, 0.04, 0.03` (sum 1.10, not renormalised). Every run saves the settings it used in `result.json`.

**Run collapse criterion.** A run counts as not converged when its mean test DSC is below 50%. Such runs are kept in the mean ± SD of the tables, and the tables also list the values without them.

---

## 5. Running the experiments

### 5.1 One run

```python
from experiment_runner import run_experiment

run_experiment("combined", loss="msa2", protocol="noaug", seed=42,
               epochs=300, patience=15)
```

**Always pass `epochs=300, patience=15`.** The default of `epochs` in the function signature is 50, which is not the protocol of the paper.

A run that already has a `result.json` is skipped, so the same command can be repeated safely.

### 5.2 Many runs (recommended)

`run_multiseed.py` starts **one new Python process per run**, so GPU and RAM are released fully after every run. This avoids the out-of-memory crashes that occur when many runs share one process.

Check what is still missing, without training:

```bash
python run_multiseed.py --list --protocol noaug
```

Reproduce all main runs (11 losses × 3 scenarios × 3 seeds, for each protocol):

```bash
LOSSES="msa2 bce_tversky_focal hybrid frs csl_ssl bil anl uncertainty region_edge ath ensemble"

nohup python run_multiseed.py --losses $LOSSES --seeds 42 123 2024 --protocol noaug > noaug.log 2>&1 &
# after it finishes (or on a second GPU):
nohup python run_multiseed.py --losses $LOSSES --seeds 42 123 2024 --protocol aug   > aug.log   2>&1 &
```

Useful options:

| Option | Effect |
|---|---|
| `--losses a b c` | subset of losses |
| `--scenarios pddca segrap combined` | subset of scenarios |
| `--seeds 42 123 2024` | seeds to run (default: 123 and 2024 only) |
| `--protocol noaug\|aug` | protocol (default: `noaug`) |
| `--epochs`, `--patience` | defaults 300 and 15; keep them |
| `--list` | print missing runs and exit |
| `--check` | compare the epoch cap of existing BCE-Tversky-Focal runs with `--epochs` |

Use `tmux` or `nohup` for long queues. **Do not run two queues on the same GPU at the same time.**

### 5.3 Interrupted runs

Finished runs are never repeated. A run that is interrupted (power loss, a killed process) has no `result.json` and restarts from epoch 0 when the same command is issued again; there is no mid-run resume. After an interruption, simply re-issue the same command.

If you suspect a run was truncated, inspect `training_log.csv` in its folder and delete the run folder before repeating it.

---

## 6. Evaluation and tables

Run these steps **after** training, in this order. They read the saved `best_model.keras` of every run and evaluate the test partition.

```bash
python per_patient_dsc.py            # -> ../TRAINED_MODEL/per_patient_dsc.csv
python surface_metrics.py            # -> ../TRAINED_MODEL/surface_metrics.csv
python table_full.py noaug           # Table 5: no augmentation
python table_full.py aug             # Table 6: with augmentation
python paired_stats.py dsc           # paired differences vs BCE-Tversky-Focal (also: asd, hd95)
```

Both `per_patient_dsc.py` and `surface_metrics.py` accept a scenario name (`pddca`, `segrap` or `combined`) to process one scenario only. They need the GPU, so run them when no training is active.

**Metric definitions**

* **DSC**: foreground-only Dice per slice (`metrics.dice_fg_only`), averaged over the test patients of a run.
* **ASD and HD95**: computed after inference in three dimensions on the 128 × 128 × 64 grid and reported in **voxel units**. The original voxel spacing is not used, so the values are not in millimetres. `surface_metrics.py` labels its output `unit_voksel` when no spacing file is given.
* **Empty predictions** give NaN surface distances and are excluded from the mean.
* **Gap** = DSC on the non-augmented training partition minus DSC on the test partition (percentage points).
* **Mean ± SD** is taken over the three seeds, each seed contributing its mean over test patients (SD with `ddof=1`).
* **Paired statistics** (`paired_stats.py`): each patient's value is first averaged over the seeds; the 95% interval is a bootstrap over patients (10,000 resamples) and the p-value is a two-sided Wilcoxon signed-rank test.

`table_full.py` ends with the line `Sel KOSONG:` followed by the list of cells that have no run yet. The table is complete when it prints `Sel KOSONG: tidak ada` (Indonesian for "none").

---

## 7. Ablation study

The ablation adds the five loss groups one at a time (cumulative), on the combined dataset without augmentation.

| Configuration | Groups and weights |
|---|---|
| `abl1` | Dice-Imbalance: w1 (Focal Tversky) + w2 (Weighted BCE) |
| `abl2` | + Boundary-HD95: w3 (Boundary Dice) + w4 (Far FP Penalty) |
| `abl3` | + Surface-Continuity: w5 (Surface) + w7 (Neighbor consistency) |
| `abl4` | + Consensus-Coherence: w8 (Consensus) + w9 (Gradient consistency) |
| Full | + Anatomy-Mining: w6 (Hard Example Mining) + w10 (Shape Prior); this is the existing `msa2` run |

Groups that are not yet added get weight 0, and the remaining weights are **not** renormalised (total weight 0.55, 0.80, 0.95, 1.02 and 1.10).

```bash
python run_ablation.py --list                       # runs still missing (12 in total)
nohup python run_ablation.py > ablation.log 2>&1 &  # 4 configurations x 3 seeds

python per_patient_dsc.py combined
python surface_metrics.py combined
python ablation_table.py                            # mean ± SD per configuration
```

The Full row is taken from the existing `msa2` runs and is not trained again.

---

## 8. Output files

Each run creates `../TRAINED_MODEL/EXP_S3_<scenario>_<loss>[_<tag>]_<protocol>_seed<seed>/` with:

| File | Content |
|---|---|
| `result.json` | settings (`loss_kwargs`, optimizer, epochs run, steps per epoch, patient counts), `train_noaug`, `tuning` and `test` metrics, `gap_percent` |
| `best_model.keras` | weights of the best epoch on the tuning partition |
| `training_log.csv` | per-epoch training and tuning metrics |

Summary files in `../TRAINED_MODEL/`:

| File | Created by |
|---|---|
| `per_patient_dsc.csv` | `per_patient_dsc.py` (columns: run, scenario, loss, tag, protocol, seed, case_id, dsc, dsc_vol) |
| `surface_metrics.csv` | `surface_metrics.py` (adds asd, hd95) |
| `table_noaug_full.tsv`, `table_aug_full.tsv` | `table_full.py` |
| `paired_stats_<metric>.csv` | `paired_stats.py` |

Patient-level metrics in these CSV files are the source of every number in the tables.

---

## 9. Known limitations and things to check

Read this before interpreting or extending the results.

1. **Shape-prior atlas in `msa2`.** `experiment_runner.py` builds the atlas (`atlas_<scenario>_train.npy`, from training patients only) only when `loss == "msa"`. For `msa2` it passes `atlas_prior=None`. Whether the Shape Prior term is active without an atlas depends on `_shape_prior_loss` in `LossFunction/MSALOSS.py`, which `MSALOSS_V2.py` inherits. **Verify this before describing the reported MSA-Loss as atlas-aware**:
   ```bash
   grep -n -A12 "_shape_prior_loss" LossFunction/MSALOSS.py
   ```
2. **MSA-Loss v1 (`msa`)** computes the Surface, Neighbor, Gradient and Consensus terms only if `sample_weight` is a dict, which Keras 3 does not pass to `call()`. In v1 these four terms are therefore always 0. v2 fixes this by taking neighbouring slices from the same batch (one volume per step). Only v2 is used in the reported tables.
3. **Voxel units.** ASD and HD95 are not in millimetres (see Section 6). The `128 × 128 × 64` grid has no physical spacing; "1.0 mm" printed during reslicing is nominal.
4. **Augmentation values.** The fixed probabilities of the five clinical transformations and the training phase fixed at epoch 50 are set in the data generator. <!-- TODO: list p1 to p5 here -->
5. **Single split.** All results use one patient-level split (seed 42), three training seeds, and test sets of 8, 24 and 32 patients. Confidence intervals are wide.
6. **Convergence.** Some competing losses collapse in some runs (all-foreground or all-background predictions); these are reported, not re-seeded.
7. **Ensemble loss.** `patch_ensemble.py` was applied once so that the Ensemble runs record `val_dice_fg_only` and save a plain U-Net `best_model.keras`. Do not run it again (it refuses if it finds the patch).
8. **Hardware.** <!-- TODO: state whether every run used the RTX 3080 Ti workstation or some used another GPU. -->
9. **No cross-dataset test, no other architecture, no defect cases.** Normal anatomy only.

---

## 10. Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| `split_60_20_20_seed42.json tidak ada` | run from the repository root and make sure the JSON file is present |
| `Killed` after several runs | many runs in one process; use `run_multiseed.py` (one process per run) and close other GPU programs |
| `python: can't open file '...py'` | the script is not in the current folder; `cd` to the repository root |
| Run stops with an empty `result.json` or none | the process was interrupted; re-issue the same command (the run restarts from epoch 0) |
| Table shows `Sel KOSONG` | those runs are missing; run `python run_multiseed.py --list`, train them, then repeat Section 6 |
| `per_patient_dsc.py` reports a difference above 0.3 points from `result.json` | the DSC definition differs from `metrics.dice_fg_only`; check `metrics.py` |

---

## 11. Citation and license

```bibtex
@article{syuhada2026msa,
  title   = {Multi-Slice Atlas-Aware Loss and Fixed-Probability Clinical Augmentation for Mandible Segmentation from CT Images: A Patient-Level Evaluation},
  author  = {Syuhada, Fahmi and Fatichah, Chastine and Fabroyir, Hadziq},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2026},
  note    = {Under review}
}
```

License: <!-- TODO: add the license (for example MIT or Apache-2.0) and a LICENSE file -->

Contact: Fahmi Syuhada, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia. Corresponding author: Chastine Fatichah (chastine@its.ac.id).
