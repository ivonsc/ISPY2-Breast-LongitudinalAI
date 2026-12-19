#!/bin/bash
# Step 0 — Get all the data the pipeline needs within the 100 GB rdlab quota, with one log per run:
#   1. I-SPY2 T0 crop (CBMS input) + I-SPY1 from Zenodo (00_download_zenodo.sh: wget -c, md5, unpack)
#   2. I-SPY2 T1–T3 from NCI IDC, streamed in batches (00c_stream_idc.py: download a batch of
#      patients -> build the step-02 tensors -> delete the batch DICOM). The ~221 GB of DICOM are
#      never on disk at once. First it checks IDC = BreastDCEDL on the T0 of 20 random patients (02b).
# Build the T0 tensors (02c) between the two: --skip-idc, then 02c, then --skip-zenodo. 02c cannot run
# while 2 is running (both write tensors_index.csv). See data/README.md.
#
# Run on the rdlab LOGIN node (compute nodes have no internet) inside tmux, from the repo root:
#     tmux new -s download
#     conda activate ispy2pcr          # needs idc-index (pip install idc-index)
#     export DATA_ROOT=/path/to/data   # metadata CSV in $DATA_ROOT/breastdcedl/metadata/
#     bash scripts/00_download_all.sh
#     (detach: Ctrl-b d ; reattach: tmux attach -t download)
# Interrupted? Run the same command again: finished Zenodo files and finished patients are skipped.
# Options: --skip-zenodo, --skip-idc, --batch-size N (default 30), --limit N (first N patients),
#          --workers N (default 2), --run-name NAME (default stream), --retry-failed,
#          --validate-t0 N (default 20), --include-unlabelled, --delete-archives (Zenodo).
#
# Disk (peak): tensors ~7.6 GB + QC ~0.4 GB + one DICOM batch (~8 GB for 30 patients, 18 GB worst
# case) + Zenodo ~31 GB (~15 GB with --delete-archives) => ~47 GB, 57 GB worst (~31 / 41 GB).
# Logs: $DATA_ROOT/logs/00_download_all_<date>.log and results/00c_stream_idc/<run>/ (stream.log,
#       batches.csv, summary.json).

set -euo pipefail

SKIP_ZENODO=0
SKIP_IDC=0
STREAM_ARGS=()
ZENODO_ARGS=()
RUN_NAME=stream
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-zenodo) SKIP_ZENODO=1 ;;
        --skip-idc) SKIP_IDC=1 ;;
        --batch-size|--limit|--workers|--validate-t0) STREAM_ARGS+=("$1" "$2"); shift ;;
        --retry-failed|--include-unlabelled) STREAM_ARGS+=("$1") ;;
        --delete-archives) ZENODO_ARGS+=("$1") ;;
        --run-name) RUN_NAME="$2"; shift ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

: "${DATA_ROOT:?set DATA_ROOT (e.g. export DATA_ROOT=/path/to/ispy2pcr_data)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
META="${META:-$DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv}"
mkdir -p "$DATA_ROOT/logs"
LOG="$DATA_ROOT/logs/00_download_all_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

if [ -z "${TMUX:-}" ] && [ -z "${STY:-}" ]; then
    echo "WARNING: not inside tmux/screen; the download stops if the SSH session drops."
fi
echo "== $(date) | host $(hostname) | DATA_ROOT=$DATA_ROOT | commit $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo n/a)"
df -h "$DATA_ROOT" | tail -1
quota -s 2>/dev/null | tail -n +2 || true

status=0
if [ "$SKIP_ZENODO" = 0 ]; then
    echo "== [1/2] Zenodo: I-SPY2 T0 crop + I-SPY1  $(date +%T)"
    bash "$HERE/00_download_zenodo.sh" ${ZENODO_ARGS[@]+"${ZENODO_ARGS[@]}"} || { echo "[FAIL] Zenodo"; status=1; }
fi

if [ "$SKIP_IDC" = 0 ]; then
    echo "== [2/2] IDC I-SPY2 T1-T3, streamed in batches  $(date +%T)"
    python -c "import idc_index" 2>/dev/null || { echo "[FAIL] idc-index not installed (pip install idc-index)"; exit 1; }
    [ -f "$META" ] || { echo "[FAIL] metadata CSV not found: $META (copy it from the CBMS repo, see data/README.md)"; exit 1; }
    python "$HERE/00c_stream_idc.py" --out "$DATA_ROOT/tensors" --dicom-dir "$DATA_ROOT/idc_tmp" \
        --meta "$META" --crop "$DATA_ROOT/zenodo" --run-name "$RUN_NAME" --results "$HERE/../results" \
        ${STREAM_ARGS[@]+"${STREAM_ARGS[@]}"} \
        || { echo "[FAIL] IDC streaming incomplete: see the SUMMARY above (re-run the same command to resume)"; status=1; }
fi

echo "== $(date) | finished, status=$status | log: $LOG"
du -sh "$DATA_ROOT"/zenodo "$DATA_ROOT"/tensors "$DATA_ROOT"/idc_tmp 2>/dev/null || true
exit "$status"
