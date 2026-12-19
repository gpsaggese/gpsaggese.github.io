#!/bin/bash
# FLUX.1 Kontext second-editor run for one instruction set, then GenEval scoring.
# Usage:  sbatch run_kontext.sh oracle_v1            (oracle instructions)
#         sbatch run_kontext.sh critic_lora400_v1    (fine-tuned critic)
# Resumable: if the job hits its time limit or is preempted, submit the same command again.
#SBATCH --job-name=kontext
#SBATCH --partition=tron
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/vyomwal5/dfar_results/logs/kontext_%x_%j.log
# For the preemptible scavenger queue, replace the partition line above with your scavenger
# settings (check: sacctmgr show assoc user=vyomwal5 format=account,partition,qos).
set -euo pipefail

CASES=${1:?usage: sbatch run_kontext.sh <oracle_v1|critic_lora400_v1>}
EDIT_ENV=${EDIT_ENV:-dfar_train}          # env with a diffusers version that has FluxKontextPipeline
GENEVAL_ENV=${GENEVAL_ENV:-geneval}
REPO=/nfshomes/vyomwal5/DFAR
R=/fs/nexus-scratch/vyomwal5/dfar_results
# Same evaluator settings as every earlier GenEval run; fill these in once.
GENEVAL_REPO=${GENEVAL_REPO:?export GENEVAL_REPO before sbatch}
GENEVAL_PYTHON=${GENEVAL_PYTHON:?export GENEVAL_PYTHON before sbatch}
DETECTOR_DIR=${DETECTOR_DIR:?export DETECTOR_DIR before sbatch}

export PYTHONNOUSERSITE=1
export HF_HOME=/fs/nexus-scratch/vyomwal5/.cache/huggingface
source /fs/nexus-scratch/vyomwal5/anaconda3/etc/profile.d/conda.sh
cd "$REPO"

OUT=$R/runs/edit/sd15_${CASES}_kontext
RES=$R/results/sd15_${CASES}_kontext_after.jsonl
echo "== $(date) | job $SLURM_JOB_ID | $CASES -> $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

conda activate "$EDIT_ENV"
python -c "import diffusers; assert hasattr(diffusers, 'FluxKontextPipeline'), diffusers.__version__; print('diffusers', diffusers.__version__)"

# 1. Smoke test: 5 edits; look at these images once the job starts.
python edit_diffusers.py --editor kontext --run $R/runs/baseline/sd15 --cases $R/oracle/sd15_${CASES}.json \
  --out ${OUT}_smoke --limit 5 --resume

# 2. Full run (skips images finished by an earlier job).
python edit_diffusers.py --editor kontext --run $R/runs/baseline/sd15 --cases $R/oracle/sd15_${CASES}.json \
  --out $OUT --resume

# 3. GenEval scoring of the edited images against the SD1.5 baseline.
conda activate "$GENEVAL_ENV"
if [ ! -f "$RES" ]; then
  python evaluate.py --run $OUT/after --geneval-repo $GENEVAL_REPO --geneval-python $GENEVAL_PYTHON \
    --detector-dir $DETECTOR_DIR --before-results $R/results/sd15_baseline_retry1.jsonl --out $RES
fi
python compare_runs.py compare --before $R/results/sd15_baseline_retry1.jsonl --after $RES
echo "== done $(date)"