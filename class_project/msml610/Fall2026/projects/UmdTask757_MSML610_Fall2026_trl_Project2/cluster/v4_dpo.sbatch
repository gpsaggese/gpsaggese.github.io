#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%j.out
#SBATCH --job-name=v4_dpo
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --mem=48G
#SBATCH --time=12:00:00

source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRL_TAG=${TRL_TAG:-_v4}
export TRL_LIMIT=${TRL_LIMIT:-0}
export TRL_OPTIM=${TRL_OPTIM:-adafactor}
export TRL_STUDENT=${TRL_STUDENT:-Qwen/Qwen2.5-1.5B-Instruct}
ROOT=/fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026
cd $ROOT/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster

TRL_STAGE=dpo python v4_train.py
