#!/bin/bash
# Second benchmark: T2I-CompBench (color / spatial / numeracy val, 300 prompts each, SAMPLES images
# per prompt) with the SAME editor (VAREdit) and its OWN judges
# (BLIP-VQA for color, UniDet for spatial and numeracy). GenEval is used only to BUILD the oracle
# instructions (stage oracle), never to score, so the ceiling and the evaluation use different judges.
#
# GEN selects the generator (default sd15): GEN=sd35 bash run_compbench.sh generate ...
#   sd15 is generated at 512px; sd35 at 1024px and then downscaled to 512px (same control as GenEval).
#   Every path below is per generator, so sd15 and sd35 never mix.
# SAMPLES images per prompt (default 4; 2 halves the cost).
# Stages (run in order; each is resumable, rerun the same command after a preemption):
#   sbatch run_compbench.sh generate   SD1.5 images                     (1 GPU)
#   sbatch run_compbench.sh ours       our critic                        (1 GPU)
#   sbatch run_compbench.sh qwen       (optional) base Qwen critic       (1 GPU)
#   sbatch run_compbench.sh judge      export + BLIP-VQA/UniDet for every finished condition (1 GPU)
#   sbatch run_compbench.sh oracle     GenEval checks the originals -> oracle instructions (1 GPU; after generate)
#   sbatch --gres=gpu:2 run_compbench.sh edit oracle   VAREdit with oracle instructions (ceiling)
#   sbatch --gres=gpu:2 run_compbench.sh edit ours     VAREdit with our critic
#   sbatch --gres=gpu:2 run_compbench.sh edit qwen     (optional) base-critic instructions
#   sbatch run_compbench.sh judge      again, to score the edited conditions
#   sbatch run_compbench.sh table      paired table                      (CPU)
# One-time evaluator setup: see setup_compbench_env.sh.
#SBATCH --job-name=compbench
#SBATCH --partition=tron
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/vyomwal5/dfar_results/logs/compbench_%x_%j.log
set -euo pipefail

STAGE=${1:?usage: sbatch run_compbench.sh <generate|ours|qwen|judge|oracle|edit NAME|table>}
ENV=${DFAR_ENV:-dfar_train}          # env used for generate.py / critic_infer.py / benchmark.py
JUDGE_ENV=${JUDGE_ENV:-t2icb}        # T2I-CompBench evaluator env (setup_compbench_env.sh)
REPO=/nfshomes/vyomwal5/DFAR
R=/fs/nexus-scratch/vyomwal5/dfar_results
CB=$R/external/T2I-CompBench
META=$R/compbench/metadata.jsonl
GEN=${GEN:-sd15}
SAMPLES=${SAMPLES:-4}
RUN=$R/runs/compbench/$GEN                 # the 512px images every stage uses
W=$R/compbench/$GEN                        # critic cases, judge outputs and tables for this generator
EDIT=$R/runs/edit/compbench_$GEN   # + _<condition>
mkdir -p $W
LORA=$R/pilot_v3/critic_sft/lora_v1/checkpoint_00400
REV=$(python3 -c "import json; print(json.load(open('$R/pilot_v3/critic_sft/lora_v1/config.json')).get('base_commit') or '')")
EVAL=$W/eval

export PYTHONNOUSERSITE=1
export HF_HOME=/fs/nexus-scratch/vyomwal5/.cache/huggingface
export TORCH_HOME=/fs/nexus-scratch/vyomwal5/.cache/torch
source /fs/nexus-scratch/vyomwal5/anaconda3/etc/profile.d/conda.sh
cd "$REPO"
echo "== $(date) | job ${SLURM_JOB_ID:-local} | GEN=$GEN SAMPLES=$SAMPLES | stage $*"

case "$STAGE" in
generate)
  conda activate "$ENV"
  [ -f $META ] || python compbench_prompts.py --dataset-dir $CB/examples/dataset --out $META
  if [ "$GEN" = sd15 ]; then
    python generate.py --model sd15 --metadata $META --out $RUN --samples $SAMPLES
  else
    python generate.py --model $GEN --metadata $META --out ${RUN}_native --samples $SAMPLES
    [ -d $RUN ] || python downscale_run.py --run ${RUN}_native --out $RUN --size 512
  fi
  ;;
ours)
  conda activate "$ENV"
  python critic_infer.py --run $RUN --adapter $LORA ${REV:+--revision $REV} --out $W/ours_cases.json
  ;;
qwen)
  conda activate "$ENV"
  # Base critic (same script and prompt as the GenEval "Qwen fixed" row). It is not resumable, so a
  # partial file from a preempted job is moved aside and the critic starts over.
  Q=$W/qwen_cases.json
  N=$(ls $RUN/*/samples/*.png | wc -l)
  if [ -f $Q ] && [ "$(python -c "import json; print(len(json.load(open('$Q'))))")" != "$N" ]; then
    mv $Q $Q.partial_$(date +%s); rm -f ${Q%.json}.config.json
  fi
  [ -f $Q ] || python create_instructions.py --run $RUN --out $Q
  ;;
oracle)
  # GenEval-derived oracle: the ORIGINAL images are checked by the unmodified GenEval evaluator
  # (Mask2Former + CLIP colors), never by the T2I-CompBench judges used for the final scores.
  # Needs GENEVAL_REPO, GENEVAL_PYTHON, DETECTOR_DIR exported (same values as every GenEval run).
  : "${GENEVAL_REPO:?export GENEVAL_REPO}" "${GENEVAL_PYTHON:?export GENEVAL_PYTHON}" "${DETECTOR_DIR:?export DETECTOR_DIR}"
  conda activate "$ENV"
  V=$W/geneval_view
  G=$W/geneval_original.jsonl
  [ -d $V ] || python compbench_geneval_oracle.py view --run $RUN --dataset-dir $CB/examples/dataset --view $V
  if [ ! -s $G ]; then
    (cd $GENEVAL_REPO && $GENEVAL_PYTHON evaluation/evaluate_images.py $V --outfile $G --model-path $DETECTOR_DIR)
  fi
  [ -f $W/geneval_oracle_covered.json ] || python oracle_instructions.py --results $G --out $W/geneval_oracle_covered.json
  [ -f $W/oracle_cases.json ] || python compbench_geneval_oracle.py complete --run $RUN --view $V \
    --oracle $W/geneval_oracle_covered.json --out $W/oracle_cases.json
  ;;
edit)
  NAME=${2:?edit needs oracle, ours, qwen or generic}
  conda activate "$ENV"
  if [ "$NAME" = generic ]; then
    python benchmark.py --mode generic --run $RUN --out ${EDIT}_generic --resume
  else
    python benchmark.py --mode qwen --cases $W/${NAME}_cases.json --run $RUN \
      --out ${EDIT}_${NAME} --resume
  fi
  ;;
judge)
  conda activate "$JUDGE_ENV"
  declare -A SRC=([original]=$RUN [qwen]=${EDIT}_qwen/after
                  [ours]=${EDIT}_ours/after [generic]=${EDIT}_generic/after
                  [oracle]=${EDIT}_oracle/after)
  for NAME in original qwen ours generic oracle; do
    # benchmark.py writes after/ as it goes: only judge a condition once every image has a record.
    if [ $NAME != original ]; then
      E=${EDIT}_$NAME
      [ -d $E ] && [ "$(ls $E/[0-9]*_[0-9]*.json 2>/dev/null | wc -l)" = "$(ls $RUN/*/samples/*.png | wc -l)" ] \
        || { echo "skip $NAME (editing not finished)"; continue; }
    fi
    [ -d $EVAL/$NAME ] || python export_compbench.py --run ${SRC[$NAME]} --out $EVAL/$NAME
    D=$EVAL/$NAME
    [ -f $D/color/annotation_blip/vqa_result.json ] || (cd $CB/BLIPvqa_eval && python BLIP_vqa.py --out_dir=$D/color)
    [ -f $D/spatial/labels/annotation_obj_detection_2d/vqa_result.json ] || (cd $CB/UniDet_eval && python 2D_spatial_eval.py --outpath $D/spatial)
    [ -f $D/numeracy/annotation_num/vqa_result.json ] || (cd $CB/UniDet_eval && python numeracy_eval.py --outpath $D/numeracy)
  done
  ;;
table)
  conda activate "$ENV"
  ARGS=()
  for NAME in generic qwen ours oracle; do
    [ -f $EVAL/$NAME/numeracy/annotation_num/vqa_result.json ] && ARGS+=(--method "$NAME" $EVAL/$NAME ${EDIT}_$NAME)
  done
  PAIR=(); [ -f $EVAL/qwen/numeracy/annotation_num/vqa_result.json ] && PAIR=(--pair ours qwen)
  SUB=(); [ -f $W/oracle_cases_covered_images.json ] && SUB=(--subset $W/oracle_cases_covered_images.json)
  python compare_compbench.py --base $EVAL/original "${ARGS[@]}" "${PAIR[@]}" "${SUB[@]}" \
    --out $W/table_$(date +%m%d_%H%M).json
  ;;
*) echo "Unknown stage $STAGE"; exit 1 ;;
esac
echo "== done $(date)"