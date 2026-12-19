#!/bin/bash
# Run Qwen-Image-Edit-2511 on the three SD1.5 instruction sets (base Qwen critic, oracle,
# fine-tuned critic) on ONE GPU, then score each with GenEval.
#   srun --gres=gpu:rtxa6000:1 --mem=96G --time=12:00:00 --pty bash
#   cd /nfshomes/vyomwal5/DFAR && bash run_qie.sh smoke     # 5 edits per set, check images + s/edit
#   cd /nfshomes/vyomwal5/DFAR && bash run_qie.sh full      # all three, resumable
# EDITOR=qie2511 bash run_qie.sh full   -> full 40-step model instead of 4-step Lightning (~10x slower)
set -euo pipefail
MODE=${1:?usage: bash run_qie.sh smoke|full}
EDITOR=${EDITOR:-qie2511-lightning}
DFAR=/nfshomes/vyomwal5/DFAR
R=/fs/nexus-scratch/vyomwal5/dfar_results
export PYTHONNOUSERSITE=1 HF_HOME=/fs/nexus-scratch/vyomwal5/.cache/huggingface
cd "$DFAR"

python -c "import diffusers,sys; ok=hasattr(diffusers,'QwenImageEditPlusPipeline'); print('diffusers',diffusers.__version__,'QwenImageEditPlusPipeline',ok); sys.exit(0 if ok else 1)" \
  || { echo "!! upgrade diffusers: pip install -U git+https://github.com/huggingface/diffusers peft"; exit 1; }

declare -A CASES=( [qwen_fixed_v1]=$R/oracle/sd15_qwen_fixed_v1.json
                   [oracle_v1]=$R/oracle/sd15_oracle_v1.json
                   [critic_lora400_v1]=$R/oracle/sd15_critic_lora400_v1.json )
for C in qwen_fixed_v1 oracle_v1 critic_lora400_v1; do
  [ -f "${CASES[$C]}" ] || { echo "!! missing case file ${CASES[$C]}"; exit 1; }
  if [ "$MODE" = smoke ]; then
    OUT=$R/runs/edit/sd15_${C}_${EDITOR}_smoke; rm -rf "$OUT"
    python edit_diffusers.py --editor "$EDITOR" --offload model --run $R/runs/baseline/sd15 \
      --cases "${CASES[$C]}" --out "$OUT" --limit 5
    echo "== look at the edited images in $OUT/after"
  else
    OUT=$R/runs/edit/sd15_${C}_${EDITOR}
    python edit_diffusers.py --editor "$EDITOR" --offload model --run $R/runs/baseline/sd15 \
      --cases "${CASES[$C]}" --out "$OUT" --resume 2>&1 | tee -a "$OUT.log"
  fi
done
[ "$MODE" = smoke ] && exit 0
echo "Editing done. Score with GenEval (your GenEval env, GENEVAL_REPO/GENEVAL_PYTHON/DETECTOR_DIR exported):"
for C in qwen_fixed_v1 oracle_v1 critic_lora400_v1; do
  echo "python evaluate.py --run $R/runs/edit/sd15_${C}_${EDITOR}/after --geneval-repo \$GENEVAL_REPO --geneval-python \$GENEVAL_PYTHON --detector-dir \$DETECTOR_DIR --before-results $R/results/sd15_baseline_retry1.jsonl --out $R/results/sd15_${C}_${EDITOR}_after.jsonl"
  echo "python compare_runs.py compare --before $R/results/sd15_baseline_retry1.jsonl --after $R/results/sd15_${C}_${EDITOR}_after.jsonl"
done
