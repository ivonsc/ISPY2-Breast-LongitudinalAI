#!/bin/bash
# Step 07 (external validation on I-SPY1, run ONCE) on rdlab, node101, CPU. Run after step 06.
# 1) I-SPY1 T0 tensors (02c --dataset spy1) and central-slice masks (02d --dataset spy1) in their OWN folders
#    (the I-SPY2 tensors_index.csv must stay unchanged: steps 05 / 06 check its md5); skipped if already built.
#    BreastDCEDL_spy1 must be unpacked under $CROP (default $DATA_ROOT/zenodo, as 02c); a BreastDCEDL_spy1.zip found
#    there is unpacked into $CROP/spy1 if no I-SPY1 NIfTI is present yet.
# 2) 07: frozen I-SPY2 models, thresholds / alpha / val-fitted fusions from the step-06 run.
# Launch from the repository root:
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/07_external_ispy1.sbatch
# Optional: RUN_NAME (default final), EVAL06 (default results/06_evaluate/final), COHORT, TEACHER, STUDENT, CONTROL, STUDENT_IMAGE,
# CROP, CROP1 (I-SPY1 crop root; default: found from its masks), META, WEIGHTS, REASON (for --additional-run-reason), EXTRA. The conda python is called directly.
#SBATCH --job-name=07_ispy1
#SBATCH --nodelist=node101
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TEACHER=${TEACHER:-results/04_train_teacher/nested_cv}
STUDENT=${STUDENT:-results/05_train_student/mm_main}             # multimodal student, full teacher
STUDENT_IMAGE=${STUDENT_IMAGE:-results/05_train_student/img10}     # image-only student, full teacher, 10 seeds (d0)
CONTROL=${CONTROL:-results/05_train_student/mm_ctrl}
EVAL06=${EVAL06:-results/06_evaluate/final}
CROP=${CROP:-$DATA_ROOT/zenodo}
META=${META:-$DATA_ROOT/breastdcedl/metadata/BreastDCEDL_metadata_min_crop.csv}
WEIGHTS=${WEIGHTS:-$DATA_ROOT/weights/weights.pt}
T1=$DATA_ROOT/tensors_ispy1
M1=$DATA_ROOT/t0_masks_ispy1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
for f in "$COHORT" "$TEACHER/config.json" "$STUDENT/config.json" "$CONTROL/config.json" "$STUDENT_IMAGE/config.json" "$EVAL06/config.json" \
         "$META" "$WEIGHTS" "$DATA_ROOT/tensors/tensors_index.csv" "$DATA_ROOT/t0_masks/masks_index.csv"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
# find errors (e.g. an unreadable sub-folder) must not kill the job silently under set -e / pipefail: || true, then
# explicit checks
MASK1=$(find "$CROP" -name 'ISPY1_*_vis1_mask.nii.gz' -print -quit 2>/dev/null || true)
if [ -z "$MASK1" ]; then
    ZIP=$(find "$CROP" -maxdepth 2 -iname 'BreastDCEDL_spy1*.zip' -print -quit 2>/dev/null || true)
    [ -n "$ZIP" ] || { echo "no I-SPY1 NIfTI masks and no BreastDCEDL_spy1*.zip under $CROP"; exit 1; }
    echo "=== unpacking $ZIP -> $CROP/spy1"
    mkdir -p "$CROP/spy1" && unzip -q -n "$ZIP" -d "$CROP/spy1"
    MASK1=$(find "$CROP" -name 'ISPY1_*_vis1_mask.nii.gz' -print -quit 2>/dev/null || true)
    [ -n "$MASK1" ] || { echo "no ISPY1_*_vis1_mask.nii.gz under $CROP after unpacking $ZIP"; exit 1; }
fi
# I-SPY1 crop root = parent of the folder holding the I-SPY1 masks (the I-SPY2 crop may also hold I-SPY1 DCE files
# named ISPY1_*_spy2_*: scanning only the I-SPY1 root avoids them; index_crop also prefers the _spy1_ copy)
CROP1=${CROP1:-$(dirname "$(dirname "$MASK1")")}
[ -d "$CROP1" ] || { echo "I-SPY1 crop root $CROP1 is not a folder"; exit 1; }
N1=$(find "$CROP1" -name 'ISPY1_*_vis1_*.nii.gz' 2>/dev/null | wc -l || true)
N12=$(find "$CROP" -name 'ISPY1_*_spy2_*' 2>/dev/null | wc -l || true)
echo "I-SPY1 crop root: $CROP1 ($N1 files); ISPY1 files named _spy2_ under $CROP: $N12"

echo "=== 02c --dataset spy1 -> $T1"
"$PY" scripts/02c_tensors_breastdcedl.py --dataset spy1 --crop "$CROP1" --out "$T1" --meta "$META" --workers 4 \
    --run-name ispy1 || echo "WARNING: 02c reported failed I-SPY1 patients (excluded and listed by 07)"
echo "=== 02d --dataset spy1 -> $M1"
"$PY" scripts/02d_t0_masks.py --dataset spy1 --crop "$CROP1" --tensors "$T1" --meta "$META" --out "$M1" \
    --workers 4 --run-name ispy1 || echo "WARNING: 02d reported failed I-SPY1 masks (excluded and listed by 07)"
# usable masks (ok and tensor_match) vs failed, listed with their reason; stop here if there is none
"$PY" -c "
import sys, pandas as pd
m = pd.read_csv(sys.argv[1])
ok = (m.status == 'ok') & m.tensor_match.astype('boolean').fillna(False)
print(f'I-SPY1 masks: {len(m)} patients, {int(ok.sum())} usable, {int((~ok).sum())} failed')
if (~ok).any():
    print(m.loc[~ok, ['pid', 'status', 'tensor_match']].to_string(index=False))
    print(m.loc[~ok, 'status'].str.split(':').str[:2].str.join(':').value_counts().to_string())
sys.exit(0 if ok.any() else 1)
" "$M1/masks_index.csv" || { echo "no usable I-SPY1 mask in $M1/masks_index.csv: see the 02d output above"; exit 1; }

REASONARG=()
if [ -n "${REASON:-}" ]; then REASONARG=(--additional-run-reason "$REASON"); fi
echo "=== 07"
"$PY" scripts/07_external_ispy1.py --cohort "$COHORT" --teacher "$TEACHER" --student "$STUDENT" --control "$CONTROL" --student-image "$STUDENT_IMAGE" \
    --eval06 "$EVAL06" --tensors "$T1" --masks "$M1" --ispy2-tensors "$DATA_ROOT/tensors" \
    --ispy2-masks "$DATA_ROOT/t0_masks" --weights "$WEIGHTS" --run-name "${RUN_NAME:-final}" \
    ${REASONARG[@]+"${REASONARG[@]}"} ${EXTRA:-}
echo "Done $(date)"
