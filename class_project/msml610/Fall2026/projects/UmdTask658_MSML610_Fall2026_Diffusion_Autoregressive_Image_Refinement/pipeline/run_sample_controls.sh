#!/bin/bash
# Job 2 (sample): does the oracle-supervised critic use the image?
#   textonly  same data, same hyperparameters and LR schedule as lora_v1, but trained on BLANK images,
#             stopped at step 400 (= our checkpoint); tested on blank images
#   ours      our checkpoint 400 on real / blank / shuffled (same task, other prompt) images
#   zeroshot  the untrained structured critic on real images (reference)
# All are scored against the oracle on the same sampled images (small_sample.py select).
# Run inside an A6000 srun:  nohup bash run_small_controls.sh > $R/logs/small_controls.log 2>&1 &
# Resumable: rerun the same command (training restarts only if its step-400 adapter is missing).
set -euo pipefail
ENV=${DFAR_ENV:-dfar_critic}
REPO=/nfshomes/vyomwal5/DFAR
R=/fs/nexus-scratch/vyomwal5/dfar_results
S=${S:-$R/small_v1}
BASE=$R/runs/baseline/sd15
RESULTS=$R/results/sd15_baseline_retry1.jsonl
LV1=$R/pilot_v3/critic_sft/lora_v1
LORA=$LV1/checkpoint_00400
TXT=$R/pilot_v3/critic_sft/lora_textonly_stop400

export PYTHONNOUSERSITE=1
export HF_HOME=/fs/nexus-scratch/vyomwal5/.cache/huggingface
source /fs/nexus-scratch/vyomwal5/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV"
cd "$REPO"
echo "== $(date) | small controls | sample $S"

[ -f $S/ids.json ] || { echo "Run small_sample.py select first (see the instructions)"; exit 1; }

# Same hyperparameters as lora_v1 (read from its config), images blanked, stop at step 400.
read -r TRAIN_RESULTS REV HP <<<"$(python - <<PY
import json
c = json.load(open("$LV1/config.json"))
keys = ("keep_repeat", "epochs", "lr", "rank", "alpha", "dropout", "accum", "warmup", "seed", "max_steps")
hp = " ".join(f"--{k.replace('_', '-')} {c[k]}" for k in keys if c.get(k) not in (None, 0))
print(c["train_results"], c.get("base_commit") or "-", hp)
PY
)"
[ "$REV" = "-" ] && REV=""
if [ ! -f $TXT/checkpoint_00400/adapter_config.json ]; then
  rm -rf $TXT
  python train_critic.py --train-results "$TRAIN_RESULTS" --out $TXT ${REV:+--revision $REV} $HP \
    --image-mode blank --save-every 100 --stop-at 400
fi
python - <<PY
import json
a, b = (json.load(open(f))["total_steps"] for f in ("$LV1/config.json", "$TXT/config.json"))
assert a == b, f"LR schedule differs from lora_v1: total_steps {b} vs {a}"
print("text-only critic: same schedule as lora_v1, total_steps", a)
PY

run() {
  NAME=$1; shift
  python critic_infer.py --run $BASE --cases $S/ids.json ${REV:+--revision $REV} --out $S/critic_$NAME.json "$@"
  [ -f $S/critic_${NAME}_score.json ] || \
    python score_critic.py --critic $S/critic_$NAME.json --results $S/original.jsonl --out $S/critic_${NAME}_score.json
}
run ours_real      --adapter $LORA
run ours_blank     --adapter $LORA --image-mode blank
run ours_shuffle   --adapter $LORA --image-mode shuffle --shuffle-seed 0
run textonly_blank --adapter $TXT/checkpoint_00400 --image-mode blank
run zeroshot_real

python - <<PY
import json
print(f"{'critic':16s}{'exact':>8s}{'any':>8s}{'edit|fail':>10s}{'edit|ok':>9s}")
for n in ("zeroshot_real", "ours_real", "ours_blank", "ours_shuffle", "textonly_blank"):
    s = json.load(open(f"$S/critic_{n}_score.json"))
    print(f"{n:16s}{100*s['exact_match_rate_on_failures']:8.1f}{100*s['any_match_rate_on_failures']:8.1f}"
          f"{100*s['edit_rate_on_failures']:10.1f}{100*s['edit_rate_on_correct']:9.1f}")
PY
echo "== done $(date)"