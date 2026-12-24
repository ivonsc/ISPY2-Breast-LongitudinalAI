#!/bin/bash
# Step 05 (distilled student) on rdlab, gpu partition, node808. Student = multimodal (STUDENT_INPUTS=image_clinical,
# default since 2026-12-24): ResNet18 (ImageNet) on the 128-px T0 tumour ROI + the 6 clinical variables concatenated
# before the head; fixed schedule of the 05c recipe RECIPE (default reg_short, chosen in diag5);
# lambda 0 .25 .5 .75 1 x seeds 0-9 = 50 models.
# Launch from the repository root, once per teacher:
#     mkdir -p slurm/logs
#     DATA_ROOT=/path/to/ispy2pcr_data sbatch slurm/05_train_student.sbatch                  # main (mm_main)
#     TEACHER_FS=clinical_emb RUN_NAME=mm_ctrl DATA_ROOT=... sbatch slurm/05_train_student.sbatch
# Image-only student (ablation d0 of step 06; e.g. the existing r18_main run): STUDENT_INPUTS=image.
# Optional: RUN_NAME (default mm_main; an existing run folder is refused), TEACHER_FS (default full), SEED (bootstrap,
# default 0), TEACHER (step-04 run folder, default results/04_train_teacher/nested_cv), COHORT, TENSORS,
# MASKS (02d, default $DATA_ROOT/t0_masks), EXTRA (e.g. "--lambdas 0 0.5 --seeds 0 1").
# The conda python is called directly.
#SBATCH --job-name=05_student
#SBATCH --partition=gpu
#SBATCH --nodelist=node808
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=~/miniforge3/envs/ispy2pcr/bin/python
: "${DATA_ROOT:?set DATA_ROOT (folder with tensors/ and t0_masks/)}"
RECIPE=${RECIPE:-reg_short}     # chosen 2026-12-24 by 05c diag5 (lambda = 0, val, ensemble AUROC at the last epoch)
COHORT=${COHORT:-results/cohort/default/cohort.csv}
TEACHER=${TEACHER:-results/04_train_teacher/nested_cv}
TEACHER_FS=${TEACHER_FS:-full}
STUDENT_INPUTS=${STUDENT_INPUTS:-image_clinical}
TENSORS=${TENSORS:-$DATA_ROOT/tensors}
MASKS=${MASKS:-$DATA_ROOT/t0_masks}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8     # deterministic cuBLAS (with torch.use_deterministic_algorithms)

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | $(date) | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
"$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}   # ImageNet ResNet18 weights cached here (fetched once)
"$PY" -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1'); print('ImageNet weights OK in', '$TORCH_HOME')"
for f in "$COHORT" "$TEACHER/config.json" "$TEACHER/$TEACHER_FS/targets_train.csv" "$TENSORS/tensors_index.csv" \
         "$MASKS/masks_index.csv"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
"$PY" scripts/05_train_student.py --cohort "$COHORT" --tensors "$TENSORS" --teacher "$TEACHER" \
    --teacher-feature-set "$TEACHER_FS" --arch resnet18 --student-inputs "$STUDENT_INPUTS" --recipe "$RECIPE" --roi-size 128 --masks "$MASKS" \
    --device cuda --run-name "${RUN_NAME:-mm_main}" --seed "${SEED:-0}" ${EXTRA:-}
echo "Done $(date)"
