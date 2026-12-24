#!/bin/bash
# Step 05b (cross-fitted student OOF probabilities on train). PREPARED, NOT TO BE LAUNCHED for now: step 06 does not
# use it (decided 2026-12-24); run only if GPU time is left. Default: selected lambda and 0 x 5 seeds x 5 folds = 50 CNNs.
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data STUDENT_RUN=results/05_train_student/main sbatch slurm/05b_crossfit_student.sbatch
# Optional: RUN_NAME (default main), EXTRA. Partition/GPU flags: adapt to rdlab (pending).
#SBATCH --job-name=05b_crossfit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${STUDENT_RUN:?set STUDENT_RUN (step-05 run folder)}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
"$PY" scripts/05b_crossfit_student.py --student-run "$STUDENT_RUN" --device cuda --run-name "${RUN_NAME:-main}" ${EXTRA:-}
echo "Done $(date)"
