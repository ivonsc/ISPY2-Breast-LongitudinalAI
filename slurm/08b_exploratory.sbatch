#!/bin/bash
# Step 08b (EXPLORATORY, decided 2026-12-26 before any result; main analysis untouched): in the step-08 framework
# (same 15 outer folds, checked against its partition.csv) E1 = clinical + T0 kinetics LR, E2 = multimodal student
# (full teacher, lambda 0.75) + auxiliary FTV-reduction head (mu 0.5); comparisons vs a and d (Holm over 4) and E5
# (AUROC per subtype of a, d, e, f, g, E1, E2). Needs the step-08 run (CV08) started; its comparisons / E5 wait until
# step 08 has finished (then resubmit: finished folds are kept).
# gpu partition, node808, 6 h limit. Resubmit the SAME command (same RUN_NAME) until "15/15 outer folds done".
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/08b_exploratory.sbatch
# Optional: RUN_NAME (main), TIME_BUDGET_H (5.5), KINETIC, CV08, COHORT, TENSORS, MASKS, EMBEDDINGS, EXTRA.
#SBATCH --job-name=08b_exploratory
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
KINETIC=${KINETIC:-results/04b_kinetic_features/v2clip/kinetic_features.csv}
CV08=${CV08:-results/08_repeated_cv/main}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
for f in "$COHORT" "$EMBEDDINGS" "$KINETIC" "$TENSORS/tensors_index.csv" "$TENSORS/idc_manifest.csv" \
         "$MASKS/masks_index.csv" "$CV08/config.json" "$CV08/partition.csv"; do
    if [ ! -f "$f" ]; then echo "missing $f"; exit 1; fi
done
# shellcheck disable=SC2086
"$PY" scripts/08b_exploratory.py --cohort "$COHORT" --tensors "$TENSORS" --masks "$MASKS" --embeddings "$EMBEDDINGS" \
    --kinetic "$KINETIC" --cv08 "$CV08" --device cuda --time-budget-h "${TIME_BUDGET_H:-5.5}" \
    --run-name "${RUN_NAME:-main}" ${EXTRA:-}
echo "Done $(date)"
