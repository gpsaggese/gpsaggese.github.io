#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%j.out
#SBATCH --job-name=v4_revise
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00

source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster

TRL_STAGE=revise python v4_build_data.py
python hf_delete.py Qwen/Qwen3-14B
