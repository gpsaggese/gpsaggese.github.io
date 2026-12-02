#!/bin/bash
# """
# Convert the six GRPO models to GGUF, check and evaluate them, and pick the
# file to put on the phone for each size.
#
# Run from the project directory on a CPU node (no GPU needed), after building
# llama.cpp (see deploy/phone/README.md):
#
#   > LLAMA_CPP_DIR=$HOME/llama.cpp ./deploy/phone/export_all.sh            # all sizes
#   > LLAMA_CPP_DIR=$HOME/llama.cpp ./deploy/phone/export_all.sh q0.5b      # one size
#
# Writes models/gguf/<name>-{f16,q8_0,q4_k_m}.gguf (gitignored) and one report
# per size in results/phone/<name>.json (committed).
#
# Environment variables:
#   EVAL_DIR   dir with real_gsm8k-test.jsonl and real_pw-depth5.jsonl
#              (default: data/processed/corpus_v2/eval)
#   LIMIT      problems per eval set (default: 500)
#   PARALLEL   parallel requests to llama-server (default: 4)
# """
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
EVAL_DIR=${EVAL_DIR:-data/processed/corpus_v2/eval}
LIMIT=${LIMIT:-500}
PARALLEL=${PARALLEL:-4}
PY=${PY:-python}
# Size -> "checkpoint dir:release name" (released GRPO models, see
# deploy/model_card.py). A function, not an associative array, so it also runs
# with the bash 3.2 of macOS.
model_entry() {
    case "$1" in
        q1m)   echo "models/grpo2_q1m_lr2e-5/final:logi-chopper-1M" ;;
        q10m)  echo "models/grpo2_q10m/final:logi-nami-10M" ;;
        q50m)  echo "models/grpo2_q50m/final:logi-sanji-50M" ;;
        q125m) echo "models/grpo2_q125m/final:logi-robin-119M" ;;
        q0.5b) echo "models/grpo2_q0.5b/final:logi-zoro-358M" ;;
        q1.5b) echo "models/grpo2_q1.5b/final:logi-luffy-1.3B" ;;
        *)     echo "" ;;
    esac
}
# The 358M model first: it is the main demo.
if [ $# -gt 0 ]; then
    SIZES=("$@")
else
    SIZES=(q0.5b q1m q10m q50m q125m q1.5b)
fi
EVALS=("$EVAL_DIR/real_gsm8k-test.jsonl" "$EVAL_DIR/real_pw-depth5.jsonl")
for f in "${EVALS[@]}"; do
    [ -f "$f" ] || { echo "Missing eval set $f (set EVAL_DIR)"; exit 1; }
done
for size in "${SIZES[@]}"; do
    entry=$(model_entry "$size")
    [ -n "$entry" ] || { echo "Unknown size $size (choose from q1m q10m q50m q125m q0.5b q1.5b)"; exit 1; }
    model=${entry%%:*}
    name=${entry##*:}
    echo "=== $size: $model -> $name"
    $PY deploy/gguf_export.py all --model "$model" --name "$name" --out models/gguf \
        --eval "${EVALS[@]}" --limit "$LIMIT" --parallel "$PARALLEL"
done
echo "Done. Files in models/gguf/, reports in results/phone/."
