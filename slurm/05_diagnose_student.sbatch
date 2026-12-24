#!/bin/bash
# Quick diagnosis of step 05 (the CNN does not learn with the A1 recipe: val AUROC ~0.56, best epoch 0 for every
# lambda). lambda = 0, seed 0, per-epoch log (train/val BCE, AUROC, SD), val only (no test metric). Four runs:
#   a1_long   A1 recipe without early stopping (60 epochs, best epoch still by val AUROC): does the train loss go down?
#   loss      best epoch / stopping / LR plateau on val BCE, at least 10 epochs, patience 10, up to 100 epochs
#   ft_cbms   fine-tuning from the published CBMS weights, 60 epochs without early stopping
#   lr1e3     A1 recipe with lr 1e-3, 60 epochs without early stopping
# Every run also writes reference.csv: val AUROC of the published CBMS CNN on the same T0 tensors (inference only).
# ~20 s per 6 epochs on an RTX 4090 -> about 15-20 min in total.
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/05_diagnose_student.sbatch
# Optional: RUN_PREFIX (default diag; existing run folders are refused), TEACHER, COHORT, TENSORS, WEIGHTS.
# GPU flags: the same as slurm/05_train_student.sbatch (adapt to the rdlab GPU node).
#SBATCH --job-name=05_diag
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/ and weights/)}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TEACHER=${TEACHER:-results/04_train_teacher/nested_cv}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
WEIGHTS=${WEIGHTS:-$DATA_ROOT/weights/weights.pt}
P=${RUN_PREFIX:-diag}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
"$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
COMMON=(--cohort "$COHORT" --tensors "$TENSORS" --teacher "$TEACHER" --device cuda --lambdas 0 --seeds 0
        --reference-weights "$WEIGHTS")
run() { local name=$1; shift; echo "=== ${P}_$name: $*"; "$PY" scripts/05_train_student.py "${COMMON[@]}" --run-name "${P}_$name" "$@"; }

run a1_long --max-epochs 60 --patience 60
run loss    --max-epochs 100 --stop-metric loss --min-epochs 10 --patience 10
run ft_cbms --max-epochs 60 --patience 60 --init cbms --weights "$WEIGHTS"
run lr1e3   --max-epochs 60 --patience 60 --lr 1e-3

"$PY" - "$P" <<'PYEOF'
import sys, pandas as pd
p = sys.argv[1]
for name in ("a1_long", "loss", "ft_cbms", "lr1e3"):
    d = f"results/05_train_student/{p}_{name}"
    h, r = pd.read_csv(f"{d}/history.csv"), pd.read_csv(f"{d}/runs.csv").iloc[0]
    ref = pd.read_csv(f"{d}/reference.csv").iloc[0]
    print(f"\n{name}: {len(h)} epochs, best epoch {r.best_epoch} (val AUROC {r.best_val_auroc:.3f}); "
          f"published CBMS on val {ref.val_auroc:.3f}")
    cols = ["epoch", "lr", "train_bce", "train_eval_bce", "train_auroc", "train_p_sd", "val_bce", "val_auroc", "val_p_sd"]
    print(h[cols].iloc[list(range(0, len(h), 5)) + [len(h) - 1]].drop_duplicates().round(4).to_string(index=False))
PYEOF
echo "Done $(date)"
