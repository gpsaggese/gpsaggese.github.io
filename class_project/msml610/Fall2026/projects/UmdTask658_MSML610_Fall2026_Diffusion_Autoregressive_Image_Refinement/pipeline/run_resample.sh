#!/bin/bash
# Job 3 (sample): resample instead of edit. Every image of the sampled prompts is regenerated once
# with SD1.5 and a new seed, scored by GenEval, and swapped in wherever a method would edit:
#   oracle-flagged resample   every GenEval failure is regenerated (the regeneration counterpart of the oracle)
#   qwen / ours resample      images the critic marks `edit` are regenerated (correct ones can regress)
# compared with the existing VAREdit results of the same instructions on the same images.
# Run inside the A4000 srun (SD1.5 + GenEval fit in 16 GB), with the GenEval exports set:
#   nohup bash run_resample.sh > $R/logs/resample.log 2>&1 &
# Resumable: rerun the same command.
set -euo pipefail
ENV=${DFAR_ENV:-dfar_train}                 # env that runs generate.py
REPO=/nfshomes/vyomwal5/DFAR
R=/fs/nexus-scratch/vyomwal5/dfar_results
S=${S:-$R/small_v1}
RS=$S/resample
BASE=$R/runs/baseline/sd15
QWEN_CASES=${QWEN_CASES:-$R/runs/edit/sd15_qwen_fixed_v1/cases.json}
OURS_CASES=${OURS_CASES:-$R/runs/edit/sd15_critic_lora400_v1/cases.json}
QWEN_AFTER=${QWEN_AFTER:-$R/results/sd15_qwen_fixed_after_v1.jsonl}
OURS_AFTER=${OURS_AFTER:-$R/results/sd15_critic_lora400_after_v1.jsonl}
ORACLE_AFTER=${ORACLE_AFTER:-$R/results/sd15_oracle_after_v1.jsonl}
: "${GENEVAL_REPO:?export GENEVAL_REPO}" "${GENEVAL_PYTHON:?export GENEVAL_PYTHON}" "${DETECTOR_DIR:?export DETECTOR_DIR}"
for f in $S/ids.json $QWEN_CASES $OURS_CASES $QWEN_AFTER $OURS_AFTER $ORACLE_AFTER; do
  [ -f $f ] || { echo "Missing $f (set the matching variable, e.g. QWEN_AFTER=...)"; exit 1; }
done

export PYTHONNOUSERSITE=1
export HF_HOME=/fs/nexus-scratch/vyomwal5/.cache/huggingface
source /fs/nexus-scratch/vyomwal5/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV"
cd "$REPO"
echo "== $(date) | resample baseline | sample $S"

[ -f $RS/metadata.jsonl ] || python small_sample.py resample-prep --before-run $BASE --ids $S/ids.json --out $RS
python generate.py --model sd15 --metadata $RS/metadata.jsonl --out $RS/gen --samples 4 --seed 1
[ -d $RS/view ] || python small_sample.py resample-view --gen-run $RS/gen --map $RS/prompt_map.json --out $RS/view
if [ ! -s $RS/view_geneval.jsonl ]; then
  (cd $GENEVAL_REPO && $GENEVAL_PYTHON evaluation/evaluate_images.py $RS/view --outfile $RS/view_geneval.jsonl \
     --model-path $DETECTOR_DIR)
fi
python small_sample.py resample-score --before $S/original.jsonl --resample $RS/view_geneval.jsonl \
  --decisions qwen $QWEN_CASES --decisions ours $OURS_CASES \
  --edited qwen $QWEN_AFTER --edited ours $OURS_AFTER --edited oracle $ORACLE_AFTER \
  --out $RS/score_$(date +%m%d_%H%M).json
echo "== done $(date)"
