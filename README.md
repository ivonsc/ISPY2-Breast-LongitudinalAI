# ISPY2-Breast-LongitudinalAI

Code for the journal extension (IEEE OJEMB Special Issue on *Multimodal Data Fusion and Digital
Twins for Next-Generation Computer-Based Medical Systems*) of:

> Sánchez-Cárdenas I-T, Cardenas M-I, Urquiza J. *Predicting Pathologic Complete Response in
> Breast Cancer: A Multimodal Benchmark Using Baseline DCE-MRI and Clinical Data.* IEEE CBMS 2026,
> pp. 449–454. https://doi.org/10.1109/CBMS69103.2026.00095
> Conference code (frozen): https://github.com/ivonsc/ISPY2-Breast-MultimodalAI (tag `v1.0-cbms2026`)

## Goal

Predict pathologic complete response (pCR) **from baseline (T0) data only**, while using the
longitudinal DCE-MRI visits (T1–T3) **only during training** as privileged information
(teacher–student distillation). At inference the model sees only T0 + clinical variables.

| Model | Training input | Test input | Role |
|---|---|---|---|
| CBMS baselines (clinical, CNN, early/late fusion) | T0 | T0 | Reference (published) |
| Teacher | T0–T3 + clinical | T0–T3 + clinical | Upper bound |
| **Student** | T0 + clinical, distilled from teacher | **T0 + clinical** | **Proposed** |

External validation: I-SPY1 (T0 only).

## Repository layout

```text
configs/            experiment configs (YAML); every run copies its config to its output folder
data/README.md      how to download and arrange the data
src/ispy2pcr/
  data/             cohort tables, 2.5D tensor building, datasets
  models/           CNN (same as CBMS), teacher, student, fusion heads
  eval/             metrics: bootstrap CIs, DeLong, calibration, thresholds
scripts/            numbered pipeline steps, run from the command line
slurm/              sbatch templates for the HPC
tests/              quick checks (run locally before using the HPC)
notebooks/          exploration only — results must come from scripts/
results/            outputs (not tracked by git)
```

## Pipeline

| Step | Script | Output |
|---|---|---|
| 0 | `scripts/00_download.md` (instructions) | raw data in `$DATA_ROOT` |
| 1 | `scripts/01_build_cohort.py` | `results/cohort/cohort.csv` (patients, splits, visits available) |
| 2 | `scripts/02_precompute_tensors.py` | 2.5D 9-channel tensors `.npy` per patient and visit |
| 0c | `scripts/00c_stream_idc.py` | T1–T3 tensors from IDC, streamed in batches (run after 2c) |
| 2c | `scripts/02c_tensors_breastdcedl.py` | T0 tensors of all I-SPY2 patients from the BreastDCEDL crop (CBMS input) |
| 3 | `scripts/03_extract_embeddings.py` | CNN embeddings per visit (frozen CBMS CNN) |
| 4 | `scripts/04_train_teacher.py` | teacher (clinical + T0 embedding + FTV T0–T3): out-of-fold train, val and test probabilities |
| 5 | `scripts/05_train_student.py` | student CNN + predictions (T0 only) |
| 6 | `scripts/06_evaluate.py` | metrics tables, DeLong, calibration, subtype, CSVs for figures |
| 7 | `scripts/07_external_ispy1.py` | external validation on I-SPY1 |

Every run writes to `results/<step>/<run_name>/` with `config.yaml`, `seed`, logs and CSV outputs,
so results can be downloaded from the HPC and figures built from the CSVs.

## Rules

- All model selection (λ, epochs, threshold) is done on **validation**. Test is evaluated once.
- Splits are the predefined BreastDCEDL splits (train 784 / val 99 / test 99).
- Clinical variables (as used in the CBMS results): `age, menopause, tum_vol, HR, HER2, TripleNeg`.

## Setup

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
export DATA_ROOT=/path/to/data          # see data/README.md
python -m pytest tests/                 # quick local checks
```

## License

MIT License (see `LICENSE`). Research use only; not intended for clinical use.
