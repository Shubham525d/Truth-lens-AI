#!/bin/bash
#SBATCH --job-name=truthlens_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/train_%j.log

set -e
mkdir -p logs

# Activate your cluster Python/Conda environment
# module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate truthlens_env

echo "Job started on $(hostname) at $(date)"
nvidia-smi

# Stage 1: Optional unimodal pre-training (recommended for stronger convergence)
python -u ml/training/train_face.py --epochs 10 --batch-size 64 --num-workers 8
python -u ml/training/train_lip.py --epochs 10 --batch-size 32 --num-workers 8
python -u ml/training/train_audio.py --epochs 10 --batch-size 32 --num-workers 8

# Stage 2: Joint Multimodal Fusion Training with Cross-Modal Attention & Stochastic Gating
python -u ml/training/train_multimodal.py --epochs 25 --batch-size 64 --num-workers 8 --lr 5e-5 --amp

echo "Training completed at $(date)"
