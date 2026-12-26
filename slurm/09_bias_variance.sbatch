#!/bin/bash
# Step 09 (bias / variance diagnosis, decided 2026-12-26 before any result; changes no model): (1) train vs val vs
# step-08 AUROC table from the saved runs, (2) learning curves 25/50/75/100 % in the step-08 framework (repeat 0),
# (3) clinical capacity sweep (LR, pairwise LR, HistGradientBoosting) on the 15 step-08 folds.
# gpu partition, node808, 6 h limit. Resumable: resubmit the SAME command (same RUN_NAME) until the log says
# "20/20 learning-curve units done"; the table is rebuilt at every run (it picks up step 08 once that has finished).
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/09_bias_variance.sbatch
# Optional: RUN_NAME (default main), TIME_BUDGET_H (5.5), TEACHER, STUDENT, CONTROL, STUDENT_IMAGE, WEIGHTS, CV08,
# PARTS (default "table capacity curves"), COHORT, TENSORS, MASKS, EMBEDDINGS, EXTRA.
#SBATCH --job-name=09_bias_variance
#SBATCH --partition=gpu
#SBATCH --nodelist=node808
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/, t0_masks/, weights/)}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
MASKS=${MASKS:-$DATA_ROOT/t0_masks}
EMBEDDINGS=${EMBEDDINGS:-results/03_embeddings/emb_T0/embeddings_T0.csv}
TEACHER=${TEACHER:-results/04_train_teacher/nested_cv}
STUDENT=${STUDENT:-results/05_train_student/mm_full}
CONTROL=${CONTROL:-results/05_train_student/mm_ctrl}
STUDENT_IMAGE=${STUDENT_IMAGE:-results/05_train_student/img10}
WEIGHTS=${WEIGHTS:-$DATA_ROOT/weights/weights.pt}
CV08=${CV08:-results/08_repeated_cv/main}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
for f in "$COHORT" "$EMBEDDINGS" "$TENSORS/tensors_index.csv" "$TENSORS/idc_manifest.csv" "$MASKS/masks_index.csv" \
         "$TEACHER/full/teacher.joblib" "$STUDENT/config.json" "$CONTROL/config.json" "$STUDENT_IMAGE/config.json" \
         "$WEIGHTS"; do
    if [ ! -f "$f" ]; then echo "missing $f"; exit 1; fi
done
OPT=()
if [ -d "$CV08" ]; then OPT+=(--cv08 "$CV08"); else echo "no $CV08: table without step-08 columns, partition not checked"; fi
# shellcheck disable=SC2086
"$PY" scripts/09_bias_variance.py --cohort "$COHORT" --tensors "$TENSORS" --masks "$MASKS" --embeddings "$EMBEDDINGS" \
    --teacher "$TEACHER" --student "$STUDENT" --control "$CONTROL" --student-image "$STUDENT_IMAGE" \
    --weights "$WEIGHTS" ${OPT[@]+"${OPT[@]}"} --parts ${PARTS:-table capacity curves} \
    --device cuda --time-budget-h "${TIME_BUDGET_H:-5.5}" --run-name "${RUN_NAME:-main}" ${EXTRA:-}
echo "Done $(date)"
