#!/bin/bash
# Teacher v2 (teacher-v2 branch) on rdlab, gpu partition, node808, after 02e:
#   04b kinetic features (CPU, seconds) -> 04c longitudinal CNN (feature sets longitudinal and t0_only; 5-fold OOF x
#   3 seeds + final models; val reported only, test predictions saved for step 06).
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/04c_teacher_v2.sbatch
# Then step 05 with the v2 teacher (main and control):
#     TEACHER=results/04c_teacher_cnn/v2 TEACHER_FS=longitudinal RUN_NAME=v2_main DATA_ROOT=... sbatch slurm/05_train_student.sbatch
#     TEACHER=results/04c_teacher_cnn/v2 TEACHER_FS=t0_only RUN_NAME=v2_ctrl DATA_ROOT=... sbatch slurm/05_train_student.sbatch
# For step 04 full_kin_cnn (needs the fold-model val / test predictions, p_teacher_folds, saved since 2026-12-25):
#     KIN_RUN=v2clip RUN_NAME=v2f EXTRA="--feature-sets longitudinal" DATA_ROOT=... sbatch slurm/04c_teacher_v2.sbatch
# (KIN_RUN new: 04b is rerun with the SER clip of 2026-12-25; same --folds 5 / --seed 0 as step 04. The tabular
# kinetics change, so its OOF need not reproduce the run v2.)
# Optional: RUN_NAME (default v2), KIN_RUN (04b run name, default v2), FUSION (attention | concat), COHORT, TENSORS,
# T0_MASKS, VISIT_MASKS, META, EXTRA (e.g. "--seeds 0").
#SBATCH --job-name=04c_teacher_v2
#SBATCH --partition=gpu
#SBATCH --nodelist=node808
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
T0_MASKS=${T0_MASKS:-$DATA_ROOT/t0_masks}
VISIT_MASKS=${VISIT_MASKS:-$DATA_ROOT/visit_masks}
META=${META:-$DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv}
KIN_RUN=${KIN_RUN:-v2}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}
echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
for f in "$COHORT" "$TENSORS/tensors_index.csv" "$T0_MASKS/masks_index.csv" "$VISIT_MASKS/visit_masks.csv" "$META"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
KIN=results/04b_kinetic_features/$KIN_RUN/kinetic_features.csv
if [ ! -f "$KIN" ]; then
    echo "=== 04b"
    "$PY" scripts/04b_kinetic_features.py --cohort "$COHORT" --tensors "$TENSORS" --t0-masks "$T0_MASKS" \
        --visit-masks "$VISIT_MASKS" --run-name "$KIN_RUN"
fi
echo "=== 04c"
"$PY" scripts/04c_teacher_longitudinal_cnn.py --cohort "$COHORT" --tensors "$TENSORS" --t0-masks "$T0_MASKS" \
    --visit-masks "$VISIT_MASKS" --meta "$META" --kinetic "$KIN" --fusion "${FUSION:-attention}" --device cuda \
    --run-name "${RUN_NAME:-v2}" ${EXTRA:-}
echo "Done $(date)"
