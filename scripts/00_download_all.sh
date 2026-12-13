#!/bin/bash
# Step 0 — Download everything the pipeline needs, in order, with one log per run:
#   1. BreastDCEDL from Zenodo (scripts/00_download_zenodo.sh: wget -c, md5, unpack)
#   2. I-SPY2 T0–T3 from NCI IDC (scripts/00_download_longitudinal.py: dry run, then download;
#      idc-index/s5cmd, re-running skips series already downloaded)
#
# Run on the rdlab LOGIN node (compute nodes have no internet) inside tmux, from the repo root:
#     tmux new -s download
#     conda activate ispy2pcr          # needs idc-index (pip install idc-index)
#     DATA_ROOT=/path/to/data bash scripts/00_download_all.sh
#     (detach: Ctrl-b d ; reattach: tmux attach -t download)
# Options: --skip-zenodo, --skip-idc, --zenodo-all (also Duke + models), --visits "T0 T1 T2 T3".
# Space needed: ~15.4 GB (Zenodo, default files) + ~316 GB (IDC T0–T3), before unpacking.
# Log: $DATA_ROOT/logs/00_download_all_<date>.log (Zenodo writes its own log as well).

set -euo pipefail

SKIP_ZENODO=0
SKIP_IDC=0
ZENODO_ARGS=()
VISITS="T0 T1 T2 T3"
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-zenodo) SKIP_ZENODO=1 ;;
        --skip-idc) SKIP_IDC=1 ;;
        --zenodo-all) ZENODO_ARGS+=(--all) ;;
        --visits) VISITS="$2"; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

: "${DATA_ROOT:?set DATA_ROOT (e.g. export DATA_ROOT=/path/to/ispy2pcr_data)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DATA_ROOT/logs"
LOG="$DATA_ROOT/logs/00_download_all_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

if [ -z "${TMUX:-}" ] && [ -z "${STY:-}" ]; then
    echo "WARNING: not inside tmux/screen; the download stops if the SSH session drops."
fi
echo "== $(date) | host $(hostname) | DATA_ROOT=$DATA_ROOT | commit $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo n/a)"
df -h "$DATA_ROOT" | tail -1

status=0
if [ "$SKIP_ZENODO" = 0 ]; then
    echo "== [1/2] Zenodo BreastDCEDL  $(date +%T)"
    bash "$HERE/00_download_zenodo.sh" ${ZENODO_ARGS[@]+"${ZENODO_ARGS[@]}"} || { echo "[FAIL] Zenodo"; status=1; }
fi

if [ "$SKIP_IDC" = 0 ]; then
    echo "== [2/2] IDC I-SPY2 visits: $VISITS  $(date +%T)"
    python -c "import idc_index" 2>/dev/null || { echo "[FAIL] idc-index not installed (pip install idc-index)"; exit 1; }
    # shellcheck disable=SC2086
    python "$HERE/00_download_longitudinal.py" --out "$DATA_ROOT/idc_ispy2" --visits $VISITS --dry-run
    # shellcheck disable=SC2086
    python "$HERE/00_download_longitudinal.py" --out "$DATA_ROOT/idc_ispy2" --visits $VISITS \
        || { echo "[FAIL] IDC download (re-run to resume)"; status=1; }
fi

echo "== $(date) | finished, status=$status | log: $LOG"
du -sh "$DATA_ROOT"/zenodo "$DATA_ROOT"/idc_ispy2 2>/dev/null || true
exit "$status"
