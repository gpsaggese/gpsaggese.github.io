#!/bin/bash
# Re-download the DFAR models into the shared HF cache, pinned to the versions the results used.
# Run with `bash download_models.sh [critic] [editor] [geneval] [sd15] [sdxl] [sd35] [flux]`
# (default: critic editor geneval). Run on a node with internet, usually the login node.
# Never paste this file into an interactive shell: `set -e` would close the shell on any error.
set -euo pipefail
export HF_HOME=/fs/nexus-scratch/vyomwal5/.cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export PYTHONNOUSERSITE=1
R=/fs/nexus-scratch/vyomwal5/dfar_results
REPO=/nfshomes/vyomwal5/DFAR
mkdir -p "$HF_HUB_CACHE"
WANT=${*:-critic editor geneval}

lock_rev() {  # pinned generator revision from model_lock.json
  python -c "import json,sys; print(json.load(open('$REPO/model_lock.json'))[sys.argv[1]]['revision'])" "$1"
}

for item in $WANT; do
  echo "=== $item"
  case $item in
    critic)
      # Same Qwen3-VL commit the LoRA critic was trained on (recorded by train_critic.py).
      REV=$(python -c "import json; print(json.load(open('$R/pilot_v3/critic_sft/lora_v1/config.json')).get('base_commit') or '')")
      if [ -z "$REV" ]; then
        echo "No base_commit recorded; downloading current main. Note this in the paper." >&2
        REV=main
      fi
      echo "Qwen/Qwen3-VL-8B-Instruct @ $REV"
      python -c "from huggingface_hub import snapshot_download as d; import sys; print(d('Qwen/Qwen3-VL-8B-Instruct', revision=sys.argv[1]))" "$REV"
      ;;
    editor)
      # Same files benchmark.py loads; compare the commit with an earlier run's weights_snapshot.
      python -c "from huggingface_hub import snapshot_download as d; print(d('HiDream-ai/VAREdit', allow_patterns=['8B-512.pth', 'infinity_vae_d56_f8_14_patchify.pth', 'flan-t5-xl/*']))"
      echo "Earlier runs used:"
      python -c "import json; print(json.load(open('$R/runs/edit/sd15_oracle_v1/settings.json')).get('weights_snapshot'))"
      ;;
    geneval)
      # GenEval's CLIP (color checks). Must run in the geneval env.
      python -c "import open_clip; open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai'); print('CLIP ViT-L-14 ok')"
      ;;
    sd15|sdxl|sd35|flux)
      # Only needed to generate NEW images. sd35 and flux are gated: run `huggingface-cli login` first.
      REPO_ID=$(python -c "import json,sys; print(json.load(open('$REPO/model_lock.json'))[sys.argv[1]]['repo'])" "$item")
      REV=$(lock_rev "$item")
      echo "$REPO_ID @ $REV"
      python -c "import diffusers, sys; print(diffusers.DiffusionPipeline.download(sys.argv[1], revision=sys.argv[2], use_safetensors=True))" "$REPO_ID" "$REV"
      ;;
    *) echo "Unknown item: $item" >&2; exit 1 ;;
  esac
done
du -sh "$HF_HUB_CACHE"/models--* 2>/dev/null || true