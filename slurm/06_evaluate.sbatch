#!/bin/bash
# Step 06 (final evaluation on test, run ONCE) on rdlab, node101. CPU only, a few minutes.
# Launch from the repository root (relative paths: results/...), after steps 04 (nested_cv) and 05 (main and
# ctrl_clinical_emb) have finished:
#     mkdir -p slurm/logs        # Slurm opens the log files before the script runs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/06_evaluate.sbatch
# Optional: RUN_NAME (default final), SEED (bootstrap, default 0), COHORT, TEACHER, STUDENT, CONTROL, STUDENT_IMAGE, TENSORS,
# WEIGHTS, CBMS_EMB (space-separated CBMS mri_embeddings_{val,test}.csv to check the CBMS CNN probabilities; optional;
# never df_img_*.csv, which come from the SSL model; default $DATA_ROOT/cbms/mri_embeddings_{val,test}.csv if present),
# EXPECT_CBMS (expected CBMS CNN val AUROC, default 0.5592),
# STUDENT_TEACHER (teacher run of the three students if not TEACHER, e.g. results/04_train_teacher/kin_v2), MAIN_FS
# (teacher feature set of STUDENT and STUDENT_IMAGE, default full; full_kin only if the step-04 teacher rule (b)
# selected it), CONTROL_FS (default clinical_emb), TEACHER_V2 (04c run: adds row g2),
# REASON (text for --additional-run-reason: a second run under 06_evaluate is refused without it), EXTRA.
# The conda environment is not activated: its python is called directly.
#SBATCH --job-name=06_evaluate
#SBATCH --nodelist=node101
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/ and weights/)}"
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TEACHER=${TEACHER:-results/04_train_teacher/nested_cv}
STUDENT=${STUDENT:-results/05_train_student/mm_main}             # multimodal student, full teacher
STUDENT_IMAGE=${STUDENT_IMAGE:-results/05_train_student/img10}     # image-only student, full teacher, 10 seeds (d0)
CONTROL=${CONTROL:-results/05_train_student/mm_ctrl}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
WEIGHTS=${WEIGHTS:-$DATA_ROOT/weights/weights.pt}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
for f in "$COHORT" "$TEACHER/config.json" "$STUDENT/config.json" "$STUDENT/predictions_ensemble.csv" "$STUDENT_IMAGE/config.json" "$STUDENT_IMAGE/predictions_ensemble.csv" \
         "$CONTROL/config.json" "$CONTROL/predictions_ensemble.csv" "$WEIGHTS"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
# Copies (never the CBMS_DIR originals) of CBMS mri_embeddings_{val,test}.csv: used by default when present.
# (no `ls | tr` pipeline: with set -e / pipefail a missing file made ls fail and killed the job silently)
if [ -z "${CBMS_EMB:-}" ]; then
    CBMS_EMB=""
    for f in "$DATA_ROOT"/cbms/mri_embeddings_val.csv "$DATA_ROOT"/cbms/mri_embeddings_test.csv; do
        if [ -f "$f" ]; then CBMS_EMB="$CBMS_EMB $f"; fi
    done
fi
CHECK=(--expected-cbms-val-auroc "${EXPECT_CBMS:-0.5592}")      # (c) = published CNN, checked on val before test
if [ -n "${CBMS_EMB// /}" ]; then
    CHECK+=(--cbms-emb-csv $CBMS_EMB)
else
    echo "WARNING: no CBMS embedding CSVs: only the val AUROC check of (c)"
fi
if [ -n "${REASON:-}" ]; then CHECK+=(--additional-run-reason "$REASON"); fi
if [ -n "${STUDENT_TEACHER:-}" ]; then CHECK+=(--student-teacher "$STUDENT_TEACHER"); fi
if [ -n "${TEACHER_V2:-}" ]; then CHECK+=(--teacher-v2 "$TEACHER_V2"); fi
CHECK+=(--main-fs "${MAIN_FS:-full}" --control-fs "${CONTROL_FS:-clinical_emb}")
"$PY" scripts/06_evaluate.py --cohort "$COHORT" --teacher "$TEACHER" --student "$STUDENT" --control "$CONTROL" --student-image "$STUDENT_IMAGE" \
    --tensors "$TENSORS" --weights "$WEIGHTS" --device cpu --run-name "${RUN_NAME:-final}" --seed "${SEED:-0}" \
    ${CHECK[@]+"${CHECK[@]}"} ${EXTRA:-}
echo "Done $(date)"
