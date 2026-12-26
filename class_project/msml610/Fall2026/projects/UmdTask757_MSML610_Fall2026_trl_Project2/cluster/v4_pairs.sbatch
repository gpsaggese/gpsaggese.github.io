#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%A_%a.out
#SBATCH --job-name=v4_pairs
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00

source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRL_TAG=${TRL_TAG:-_v4}
export TRL_LIMIT=${TRL_LIMIT:-0}
export TRL_NUM_SHARDS=${TRL_NUM_SHARDS:-1}
ROOT=/fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026
cd $ROOT/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster

TRL_STAGE=verify python v4_build_data.py \
    && TRL_STAGE=corrupt python v4_build_data.py
