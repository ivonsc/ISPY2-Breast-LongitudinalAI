#!/bin/bash
# Step 08 (complementary sensitivity analysis, decided 2026-12-26 before any result): repeated CV (5 folds x 3
# repeats) on the 982 I-SPY2 patients; clinical LR, clinical_emb LR, full teacher (upper bound) and the multimodal
# students lambda 0 / full 0.75 / clinical_emb 0.5 (5 seeds each), retrained inside every outer fold.
# gpu partition, node808, 6 h limit. Resumable fold by fold: resubmit the SAME command (same RUN_NAME) until the log
# says "15/15 outer folds done"; the script stops on its own before a fold that would pass TIME_BUDGET_H.
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/08_repeated_cv.sbatch
# Optional: RUN_NAME (default main), TIME_BUDGET_H (default 5.5), COHORT, TENSORS, MASKS, EMBEDDINGS, EXTRA.
#SBATCH --job-name=08_repeated_cv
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
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/ and t0_masks/)}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
MASKS=${MASKS:-$DATA_ROOT/t0_masks}
EMBEDDINGS=${EMBEDDINGS:-results/03_embeddings/emb_T0/embeddings_T0.csv}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
for f in "$COHORT" "$EMBEDDINGS" "$TENSORS/tensors_index.csv" "$TENSORS/idc_manifest.csv" "$MASKS/masks_index.csv"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
"$PY" scripts/08_repeated_cv.py --cohort "$COHORT" --tensors "$TENSORS" --masks "$MASKS" --embeddings "$EMBEDDINGS" \
    --device cuda --time-budget-h "${TIME_BUDGET_H:-5.5}" --run-name "${RUN_NAME:-main}" ${EXTRA:-}
echo "Done $(date)"
