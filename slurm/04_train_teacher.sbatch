#!/bin/bash
# Step 04 (teacher LR) on rdlab, node101. CPU only, a few minutes.
# Launch from the repository root (relative paths: results/...):
#     mkdir -p slurm/logs        # Slurm opens the log files before the script runs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/04_train_teacher.sbatch
# Optional: RUN_NAME (default feature_sets; an existing run folder is refused), SEED (default 0), EMBEDDINGS (default the step-03 rdlab run emb_T0),
# COHORT, TENSORS, EXTRA (more arguments for the script, e.g. "--missing exclude").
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
for f in "$COHORT" "$EMBEDDINGS" "$TENSORS/tensors_index.csv" "$TENSORS/idc_manifest.csv"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
"$PY" scripts/04_train_teacher.py --cohort "$COHORT" --embeddings "$EMBEDDINGS" --tensors "$TENSORS" \
    --run-name "${RUN_NAME:-feature_sets}" --seed "${SEED:-0}" ${EXTRA:-}
echo "Done $(date)"
