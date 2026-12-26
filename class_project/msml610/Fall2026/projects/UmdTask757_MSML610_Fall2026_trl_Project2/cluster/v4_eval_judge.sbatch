#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%j.out
#SBATCH --job-name=v4_eval_judge
#SBATCH --gres=gpu:rtxa5000:2
#SBATCH --mem=96G
#SBATCH --time=16:00:00

source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRL_LIMIT=${TRL_LIMIT:-0}
export TRL_MODELS=${TRL_MODELS:-}
export TRL_JUDGE=${TRL_JUDGE:-microsoft/phi-4}
ROOT=/fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026
cd $ROOT/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster

TRL_STAGE=judge python v4_final_eval.py
