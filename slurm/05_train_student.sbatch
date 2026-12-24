#!/bin/bash
# Step 05 (distilled student CNN) on rdlab, one GPU. Default grid: 5 lambdas x 5 seeds = 25 CNNs (CBMS recipe,
# at most 60 epochs each on 784 x (9, 256, 256)).
# Launch from the repository root (relative paths: results/...):
#     mkdir -p slurm/logs        # Slurm opens the log files before the script runs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/05_train_student.sbatch
# Optional: RUN_NAME (default main; an existing run folder is refused), SEED (bootstrap seed, default 0),
# TEACHER (step-04 run folder, default results/04_train_teacher/nested_cv), COHORT, TENSORS,
# EXTRA (more arguments, e.g. "--lambdas 0 0.5 --seeds 0 1").
# Partition/GPU flags: adapt to rdlab (pending). The conda python is called directly.
#SBATCH --job-name=05_student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/)}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TEACHER=${TEACHER:-results/04_train_teacher/nested_cv}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8     # deterministic cuBLAS (with torch.use_deterministic_algorithms)

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
for f in "$COHORT" "$TEACHER/config.json" "$TEACHER/full/targets_train.csv" "$TENSORS/tensors_index.csv"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
"$PY" scripts/05_train_student.py --cohort "$COHORT" --tensors "$TENSORS" --teacher "$TEACHER" \
    --device cuda --run-name "${RUN_NAME:-main}" --seed "${SEED:-0}" ${EXTRA:-}
echo "Done $(date)"
