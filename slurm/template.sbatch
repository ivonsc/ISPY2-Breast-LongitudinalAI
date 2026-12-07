#!/bin/bash
# Generic Slurm template. Adapt partition/account/modules to the cluster.
# Usage: sbatch --export=STEP=scripts/05_train_student.py,CONFIG=configs/default.yaml,SEED=0 slurm/template.sbatch
#SBATCH --job-name=ispy2pcr
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
##SBATCH --partition=<gpu_partition>
##SBATCH --account=<account>

set -euo pipefail
mkdir -p slurm/logs

# module load cuda/12.1   # adapt to the cluster
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ispy2pcr

export DATA_ROOT=${DATA_ROOT:-$SCRATCH/ispy2pcr_data}
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}

echo "Job $SLURM_JOB_ID | step=$STEP | config=$CONFIG | seed=${SEED:-0} | $(date)"
git rev-parse HEAD 2>/dev/null || true
python "$STEP" --config "$CONFIG" --seed "${SEED:-0}"
echo "Done $(date)"
