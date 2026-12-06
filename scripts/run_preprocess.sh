#!/bin/bash
#SBATCH --job-name=truthlens_preprocess
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/preprocess_%j.log

set -e
mkdir -p logs

# Activate your cluster Python/Conda environment (edit module/env name if needed)
# module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate truthlens_env

echo "Job started on $(hostname) at $(date)"
echo "Checking ffmpeg..."
which ffmpeg

python -u ml/utils/preprocessing.py
python -u ml/utils/split_dataset.py

echo "Preprocessing & splitting completed at $(date)"
