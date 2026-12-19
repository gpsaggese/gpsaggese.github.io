#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --cpus-per-task=2
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%j.out
#SBATCH --job-name=v4_assemble
#SBATCH --mem=16G
#SBATCH --time=01:00:00

source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
export TRL_TAG=${TRL_TAG:-_v4}
export TRL_LIMIT=${TRL_LIMIT:-0}
export TRL_NUM_SHARDS=${TRL_NUM_SHARDS:-1}
ROOT=/fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026
cd $ROOT/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster

TRL_STAGE=assemble python v4_build_data.py \
    && python hf_delete.py Akhil-Theerthala/Kuvera-8B-qwen3-v0.2.1 \
        MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli BAAI/bge-reranker-base
