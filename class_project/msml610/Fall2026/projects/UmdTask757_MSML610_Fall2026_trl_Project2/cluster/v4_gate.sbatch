#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%j.out
#SBATCH --job-name=v4_gate
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00

source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster

TRL_STAGE=gate python v4_build_data.py
python hf_delete.py allenai/OLMo-2-1124-13B-Instruct
TRL_STAGE=assemble python v4_build_data.py
