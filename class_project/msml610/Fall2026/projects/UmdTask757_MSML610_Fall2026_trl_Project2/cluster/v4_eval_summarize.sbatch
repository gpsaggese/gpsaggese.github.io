#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --cpus-per-task=2
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%j.out
#SBATCH --job-name=v4_eval_summarize
#SBATCH --mem=16G
#SBATCH --time=01:00:00

source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRL_LIMIT=${TRL_LIMIT:-0}
export TRL_MODELS=${TRL_MODELS:-}
ROOT=/fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026
cd $ROOT/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster

TRL_STAGE=summarize python v4_final_eval.py
