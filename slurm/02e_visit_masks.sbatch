#!/bin/bash
# Step 02e (teacher-v2 branch) on rdlab, node101 (internet; the login node gives MemoryError with the IDC index):
# downloads ONLY the Analysis Mask SEG of every ok T1-T3 visit (~3 GB in all, in batches, deleted after use) and
# saves the centre-slice masks + ROI centres in $DATA_ROOT/visit_masks. Resumable: relaunch to retry failures.
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/02e_visit_masks.sbatch
# Optional: TENSORS, OUT, DICOM_DIR (temporary SEG folder), BATCH (visits per batch, default 50), EXTRA.
#SBATCH --job-name=02e_masks
#SBATCH --nodelist=node101
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT}"
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
for f in "$TENSORS/tensors_index.csv" "$TENSORS/idc_manifest.csv"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
"$PY" scripts/02e_visit_masks.py --tensors "$TENSORS" --out "${OUT:-$DATA_ROOT/visit_masks}" \
    --dicom-dir "${DICOM_DIR:-$DATA_ROOT/seg_tmp}" --batch-size "${BATCH:-50}" ${EXTRA:-}
echo "Done $(date)"
