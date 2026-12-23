#!/bin/bash
# Step 00c on rdlab node101: retry the patients in <tensors>/stream_failed.csv (e.g. the 9 later visits
# whose T0 phases are absent, now built with the nearest phase, phase_source="clamped").
# Not on the login node: loading the IDC index there gives MemoryError. node101 needs internet (IDC).
# Launch from the repository root:
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/00c_retry_failed.sbatch
# Then: slurm/04_train_teacher.sbatch (e.g. sbatch --dependency=afterok:<jobid> ...).
# --accept-code-change: the step-02 change of 2026-12-24 (clamp_missing) only affects visits that failed
# before, so it cannot alter the tensors already built; the change is recorded in stream_config.json.
# Optional: RUN_NAME (default retry_clamped), WORKERS (default 4), EXTRA (more arguments).
# The conda environment is not activated: its python is called directly (source does not work with --wrap).
#SBATCH --job-name=00c_retry
#SBATCH --nodelist=node101
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
rc=0
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/, idc_tmp/, breastdcedl/)}"
META=${META:-$DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv}

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
[ -f "$DATA_ROOT/tensors/stream_failed.csv" ] && { echo "stream_failed.csv:"; cat "$DATA_ROOT/tensors/stream_failed.csv"; }
"$PY" scripts/00c_stream_idc.py --out "$DATA_ROOT/tensors" --dicom-dir "$DATA_ROOT/idc_tmp" --meta "$META" \
    --retry-failed --accept-code-change --validate-t0 0 --workers "${WORKERS:-4}" \
    --run-name "${RUN_NAME:-retry_clamped}" ${EXTRA:-} || rc=$?
"$PY" - "$DATA_ROOT/tensors" <<'PYEOF' || echo "summary failed (00c exit code kept)"
import os, sys
import pandas as pd
d = sys.argv[1]
idx = pd.read_csv(os.path.join(d, "tensors_index.csv"))
c = idx[idx.phase_source == "clamped"]
print(f"clamped visits: {len(c)}")
cols = [k for k in ("pid", "visit", "phases_requested", "phase_pre", "phase_early", "phase_late", "status") if k in c]
if len(c):
    print(c[cols].to_string(index=False))
    if (c.phase_pre != 0).any():
        print("WARNING: a clamped visit has no pre-contrast phase 0; never use its tensor as T1-T3 image input")
f = os.path.join(d, "stream_failed.csv")
n = len(pd.read_csv(f)) if os.path.exists(f) and os.path.getsize(f) > 1 else 0
print(f"patients still failed: {n}")
PYEOF
echo "Done $(date) | 00c exit code $rc"
exit "$rc"
