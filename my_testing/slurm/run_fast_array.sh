#!/bin/bash
#SBATCH --job-name=mora_fast
#SBATCH --account=dl_2026_fall
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/%x-%A_%a.out

source /shared/anaconda/anaconda/bin/activate
conda activate dl

MODELS=("distilled_MoRA" "satclip" "geoclip")
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd ~/projects/mora/my_testing
python -u scripts/04_reproduction_pytorch_fast.py --model "$MODEL"