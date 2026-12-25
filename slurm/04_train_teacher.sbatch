#!/bin/bash
# Step 04 (teacher LR) on rdlab, node101. CPU only, a few minutes.
# Launch from the repository root (relative paths: results/...):
#     mkdir -p slurm/logs        # Slurm opens the log files before the script runs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/04_train_teacher.sbatch
# Optional: RUN_NAME (default nested_cv; an existing run folder is refused), SEED (default 0), EMBEDDINGS (default the step-03 rdlab run emb_T0),
# COHORT, TENSORS, EXTRA (more arguments for the script, e.g. "--missing exclude").
# teacher-v2: KINETIC (04b kinetic_features.csv) adds full_kin; CNN_TEACHER (04c run saved with p_teacher_folds, same
# --folds / --seed) adds full_kin_cnn (needs KINETIC). The four base sets are refitted in the same run (same folds):
#     KINETIC=results/04b_kinetic_features/v2clip/kinetic_features.csv CNN_TEACHER=results/04c_teacher_cnn/v2f \
#         RUN_NAME=kin_v2 DATA_ROOT=... sbatch slurm/04_train_teacher.sbatch
# The conda environment is not activated: its python is called directly (source does not work with --wrap).
#SBATCH --job-name=04_teacher
#SBATCH --nodelist=node101
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/)}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
EMBEDDINGS=${EMBEDDINGS:-results/03_embeddings/emb_T0/embeddings_T0.csv}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
OPT=()
[ -n "${KINETIC:-}" ] && OPT+=(--kinetic "$KINETIC")
[ -n "${CNN_TEACHER:-}" ] && OPT+=(--cnn-teacher "$CNN_TEACHER")
for f in "$COHORT" "$EMBEDDINGS" "$TENSORS/tensors_index.csv" "$TENSORS/idc_manifest.csv" ${KINETIC:-} \
         ${CNN_TEACHER:+$CNN_TEACHER/config.json}; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
"$PY" scripts/04_train_teacher.py --cohort "$COHORT" --embeddings "$EMBEDDINGS" --tensors "$TENSORS" \
    --run-name "${RUN_NAME:-nested_cv}" --seed "${SEED:-0}" ${OPT[@]+"${OPT[@]}"} ${EXTRA:-}
echo "Done $(date)"
