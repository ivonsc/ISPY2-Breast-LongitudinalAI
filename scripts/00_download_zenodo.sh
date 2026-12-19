#!/bin/bash
# Step 0a — Download BreastDCEDL from Zenodo (record 17274053), check md5, unpack, log.
#
# Run on the rdlab LOGIN node inside tmux (downloads are resumable with wget -c):
#     tmux new -s zenodo
#     DATA_ROOT=/path/to/data bash scripts/00_download_zenodo.sh --delete-archives
#     (detach: Ctrl-b d ; reattach: tmux attach -t zenodo)
#
# Default: spy2_crop_min_{dce,mask}.tar.gz (12.4 GB; I-SPY2 T0 = the CBMS input, step 02c) and
# BreastDCEDL_spy1.zip (3.0 GB; I-SPY1 external validation). ~31 GB with the unpacked copies;
# --delete-archives deletes each archive once unpacked (~15 GB left, ~28 GB peak).
# --all adds README, LICENSE, BreastDCEDL_duke.tar.gz (8.7 GB) and BreastDCEDL_models.tar.gz (0.3 GB).
# Outputs: $DATA_ROOT/zenodo/archives/*  (downloads), $DATA_ROOT/zenodo/<archive name>/ (unpacked),
#          $DATA_ROOT/zenodo/md5sums.txt, $DATA_ROOT/logs/00_download_zenodo_<date>.log
# Re-running is safe: finished files whose md5 matches are skipped; unpacked folders are not
# unpacked again (a .done marker is written after a successful extraction).

set -euo pipefail

RECORD=17274053
BASE="https://zenodo.org/records/${RECORD}/files"
ALL=0
DELETE=0
for a in "$@"; do
    case "$a" in
        --all) ALL=1 ;;
        --delete-archives) DELETE=1 ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "unknown argument: $a" >&2; exit 2 ;;
    esac
done

: "${DATA_ROOT:?set DATA_ROOT (e.g. export DATA_ROOT=/path/to/ispy2pcr_data)}"
OUT="$DATA_ROOT/zenodo"
ARCH="$OUT/archives"
LOGDIR="$DATA_ROOT/logs"
mkdir -p "$ARCH" "$LOGDIR"
LOG="$LOGDIR/00_download_zenodo_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

# name  md5  (from https://zenodo.org/api/records/17274053, checked 2026-12-13)
FILES=(
    "spy2_crop_min_mask.tar.gz db215608030f46f0939ebd16f70192d3"
    "spy2_crop_min_dce.tar.gz 9971c332c03829ca27dc738bc7a52752"
    "BreastDCEDL_spy1.zip e6509c6efa5b0e3370528e8a12ed6b23"
)
if [ "$ALL" = 1 ]; then
    FILES+=(
        "README_BreastDCEDL_dataset.pdf 34fca93f0609317186de02813db5a21b"
        "LICENSE 7ed907558d777bfad3b908bd7f281ad8"
        "BreastDCEDL_duke.tar.gz 38bf3f0518ff930e96ddb8dddd630504"
        "BreastDCEDL_models.tar.gz 8096eea314a326abd284b7d95837c0d5"
    )
fi

echo "== $(date) | host $(hostname) | record $RECORD -> $OUT"
df -h "$DATA_ROOT" | tail -1

fail=0
for entry in "${FILES[@]}"; do
    read -r name md5 <<< "$entry"
    f="$ARCH/$name"
    dest="$OUT/${name%%.*}"
    if [ ! -f "$f" ] && [ -f "$dest/.done" ]; then
        echo "[skip] $name already unpacked in $dest (archive deleted)"
        continue
    fi
    if [ -f "$f" ] && [ "$(md5sum "$f" | cut -d' ' -f1)" = "$md5" ]; then
        echo "[skip] $name already downloaded, md5 OK"
    else
        echo "[get ] $name  $(date +%T)"
        wget -c --tries=20 --waitretry=30 --retry-connrefused --progress=dot:giga \
             -O "$f" "$BASE/$name?download=1" || { echo "[FAIL] wget $name"; fail=1; continue; }
        got=$(md5sum "$f" | cut -d' ' -f1)
        if [ "$got" != "$md5" ]; then
            echo "[FAIL] md5 $name: got $got expected $md5 (delete the file and re-run)"
            fail=1; continue
        fi
        echo "[ ok ] $name md5 $md5"
    fi
    grep -q " $name\$" "$OUT/md5sums.txt" 2>/dev/null || echo "$md5  $name" >> "$OUT/md5sums.txt"

    case "$name" in
        *.tar.gz|*.zip)
            if [ -f "$dest/.done" ]; then
                echo "[skip] $name already unpacked in $dest"
                if [ "$DELETE" = 1 ]; then rm -f "$f"; fi
                continue
            fi
            echo "[unpk] $name -> $dest  $(date +%T)"
            mkdir -p "$dest"
            if [[ "$name" == *.zip ]]; then
                unzip -q -o "$f" -d "$dest"
            else
                tar -xzf "$f" -C "$dest"
            fi
            echo "$md5" > "$dest/.done"
            echo "[ ok ] unpacked $(find "$dest" -type f | wc -l) files"
            if [ "$DELETE" = 1 ]; then rm -f "$f"; echo "[ rm ] $name (md5 kept in md5sums.txt)"; fi
            ;;
        *) cp -f "$f" "$OUT/$name" ;;
    esac
done

echo "== $(date) | finished, fail=$fail | log: $LOG"
du -sh "$OUT"/* 2>/dev/null || true
exit "$fail"
