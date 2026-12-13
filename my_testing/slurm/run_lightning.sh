#!/bin/bash
#SBATCH --job-name=mora_lightning_10s
#SBATCH --account=dl_2026_fall
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/%x-%j.out

source /shared/anaconda/anaconda/bin/activate
conda activate dl

cd ~/projects/MoRA/my_testing
python -u scripts/03_reproduction_lightning_3.py