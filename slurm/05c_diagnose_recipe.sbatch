#!/bin/bash
# Second diagnosis of the student recipe (lambda = 0, train/val only, test never read), on one GPU:
#   0. 02d: central-slice T0 masks from the BreastDCEDL crop (if $MASKS/masks_index.csv is missing, has failed rows
#      or no roi_fallback column); every mask is checked against its tensor (rebuilt tensor identical to
#      <pid>_T0.npy), else the job stops. An empty central-slice mask is not a failure: ROI on the crop centre
#      (roi_fallback=1), warned in the summary.
#   1. checks: label mapping (5 examples + cross-check with the metadata) and overfitting of 32 train patients
#      (CBMS CNN and ResNet18, lr 1e-3, no augmentation, 100 epochs). The job stops here (exit code 2, variants not
#      run) only if NEITHER architecture reaches a train AUROC of 0.95 (data / label bug); an architecture that does
#      not pass is reported and its variants still run. EXTRA="--skip-overfit-gate" never stops.
#   2. variants roi96_cbmscnn, roi128_cbmscnn, roi96_resnet18, roi96_resnet18_mask; seeds 0 1 2; per-epoch table and
#      val AUROC of the 3-seed ensemble (results/05c_diagnose_recipe/<RUN_NAME>/summary.csv).
# ResNet18 downloads its ImageNet weights (~45 MB, cached in ~/.cache/torch) on first use: the node needs internet.
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/05c_diagnose_recipe.sbatch
# Optional: RUN_NAME (default diag2; an existing folder is refused), COHORT, TENSORS, MASKS (default
# $DATA_ROOT/t0_masks), CROP (default $DATA_ROOT/zenodo), META, VARIANTS, RECIPES (default base; see 05c header),
# CHECKS (default --checks; CHECKS= skips the checks), EXTRA. GPU flags as in 05_train_student.sbatch.
# Regularisation diagnosis (diag4; selection by the ensemble val AUROC at the last epoch, fixed before the results):
#     RUN_NAME=diag4 CHECKS= VARIANTS=roi128_resnet18 RECIPES="reg_short reg_strong reg_freeze reg_smooth" \
#         DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/05c_diagnose_recipe.sbatch
#SBATCH --job-name=05c_diag
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/, zenodo/ and breastdcedl/)}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
MASKS=${MASKS:-$DATA_ROOT/t0_masks}
CROP=${CROP:-$DATA_ROOT/zenodo}
META=${META:-$DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv}
VARIANTS=${VARIANTS:-roi96_cbmscnn roi128_cbmscnn roi96_resnet18 roi96_resnet18_mask}
RECIPES=${RECIPES:-base}
CHECKS=${CHECKS---checks}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
"$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
# (re)build the masks if the index is missing, has failed rows or predates the ROI fallback column
if ! "$PY" -c "import sys, pandas as pd; m = pd.read_csv(sys.argv[1]); sys.exit(0 if 'roi_fallback' in m and (m.status == 'ok').all() else 1)" "$MASKS/masks_index.csv" 2>/dev/null; then
    echo "=== 02d: T0 masks -> $MASKS"
    "$PY" scripts/02d_t0_masks.py --crop "$CROP" --tensors "$TENSORS" --meta "$META" --out "$MASKS" \
        --workers "${SLURM_CPUS_PER_TASK:-4}" --run-name "${RUN_NAME:-diag2}"
fi
echo "=== 05c: ${CHECKS:-no checks} | variants: $VARIANTS | recipes: $RECIPES"
set +e
"$PY" scripts/05c_diagnose_recipe.py --cohort "$COHORT" --tensors "$TENSORS" --masks "$MASKS" --meta "$META" \
    $CHECKS --variants $VARIANTS --recipes $RECIPES --seeds 0 1 2 --device cuda --run-name "${RUN_NAME:-diag2}" ${EXTRA:-}
rc=$?
set -e
[ $rc -eq 2 ] && echo "STOPPED: no architecture passed the overfitting check (see overfit_summary.csv); variants not run"
echo "Done $(date) (exit $rc)"
exit $rc
