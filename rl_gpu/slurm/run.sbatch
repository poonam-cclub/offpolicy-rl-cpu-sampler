#!/bin/bash
# Generic 1-GPU, <=40-min job (project rule). Usage, from your team folder:
#   sbatch -J prepass1 slurm/run.sbatch prepass.py --model $MODEL --rollouts data/r0.jsonl --out data/prepass_r0.pt
#SBATCH -p gpu
#SBATCH --reservation=bhaskera
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=8
#SBATCH -o logs/%x_%j.out

source /scratch/ldls-iiitd/ldls2026/master/env.sh
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1          # compute nodes may have no internet; download on login node first
export TOKENIZERS_PARALLELISM=false
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
START=$(date +%s)
python "$@"
STATUS=$?
MIN=$(( ($(date +%s) - START + 59) / 60 ))
echo "$(date +%F),$SLURM_JOB_NAME,$MIN,exit=$STATUS job=$SLURM_JOB_ID" >> gpu_budget.csv
exit $STATUS
