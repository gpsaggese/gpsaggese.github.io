#!/bin/bash
#SBATCH --job-name=trl_judge
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%j.out
source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
python /fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster/generate_judge_pairs.py
