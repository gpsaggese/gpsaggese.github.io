#!/bin/bash
# Cross-judge check: re-score EXISTING GenEval images (original and edited) with T2I-CompBench's
# judges (BLIP-VQA, UniDet). No generation, no critic, no editing: only judging.
#
# Usage (NAME=FOLDER pairs; the first must be original=<original images>; edited folders are the
# benchmark.py/edit_diffusers.py after/ folders):
#   sbatch run_crossjudge.sh sd15 original=$R/runs/baseline/sd15 \
#       oracle=<oracle run>/after ours=<lora400 run>/after qwen=<qwen run>/after generic=<generic run>/after
#   sbatch run_crossjudge.sh sd35 original=<sd35 512 run> oracle=<...>/after ours=<...>/after qwen=<...>/after
# Resumable: finished exports and judge outputs are skipped on resubmission.
#SBATCH --job-name=crossjudge
#SBATCH --partition=tron
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/vyomwal5/dfar_results/logs/crossjudge_%x_%j.log
set -euo pipefail

GEN=${1:?usage: sbatch run_crossjudge.sh <generator label> original=DIR NAME=DIR ...}; shift
ENV=${DFAR_ENV:-dfar_train}
JUDGE_ENV=${JUDGE_ENV:-t2icb}
REPO=/nfshomes/vyomwal5/DFAR
R=/fs/nexus-scratch/vyomwal5/dfar_results
CB=$R/external/T2I-CompBench
OUT=$R/crossjudge/$GEN

export PYTHONNOUSERSITE=1
export HF_HOME=/fs/nexus-scratch/vyomwal5/.cache/huggingface
export TORCH_HOME=/fs/nexus-scratch/vyomwal5/.cache/torch
source /fs/nexus-scratch/vyomwal5/anaconda3/etc/profile.d/conda.sh
cd "$REPO"
echo "== $(date) | job ${SLURM_JOB_ID:-local} | $GEN $*"
[[ "$1" == original=* ]] || { echo "First pair must be original=<dir>"; exit 1; }

NAMES=()
conda activate "$ENV"
for PAIR in "$@"; do
  NAME=${PAIR%%=*}; DIR=${PAIR#*=}
  [ -d "$DIR" ] || { echo "Missing folder for $NAME: $DIR"; exit 1; }
  [ -d $OUT/$NAME ] || python export_geneval_for_compbench.py --run "$DIR" --compbench-dataset $CB/examples/dataset --out $OUT/$NAME
  NAMES+=("$NAME")
done

conda activate "$JUDGE_ENV"
for NAME in "${NAMES[@]}"; do
  D=$OUT/$NAME
  for C in color object; do
    [ -f $D/$C/annotation_blip/vqa_result.json ] || (cd $CB/BLIPvqa_eval && python BLIP_vqa.py --out_dir=$D/$C)
  done
  [ -f $D/spatial/labels/annotation_obj_detection_2d/vqa_result.json ] || (cd $CB/UniDet_eval && python 2D_spatial_eval.py --outpath $D/spatial)
  [ -f $D/numeracy/annotation_num/vqa_result.json ] || (cd $CB/UniDet_eval && python numeracy_eval.py --outpath $D/numeracy)
done

conda activate "$ENV"
ARGS=()
for PAIR in "${@:2}"; do
  NAME=${PAIR%%=*}; DIR=${PAIR#*=}
  ARGS+=(--method "$NAME" $OUT/$NAME "$(dirname "$DIR")")   # benchmark.py records sit next to after/
done
PAIRS=(); [[ " ${NAMES[*]} " == *" ours "* && " ${NAMES[*]} " == *" qwen "* ]] && PAIRS=(--pair ours qwen)
python compare_compbench.py --base $OUT/original "${ARGS[@]}" "${PAIRS[@]}" --out $OUT/table_$(date +%m%d_%H%M).json
echo "== done $(date)"