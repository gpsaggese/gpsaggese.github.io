#!/bin/bash
set -euo pipefail
cd /nfshomes/vyomwal5/DFAR
export PYTHONNOUSERSITE=1

P=/fs/nexus-scratch/vyomwal5/dfar_results/pilot_v3
C=$P/critic_sft
RUN=$P/rescore/dev_before_v1
RES=$P/results/dev_before_fixedmeta_v1.jsonl
OUT=$C/dev_eval_lora_v1
NGPU=${NGPU:-2}
REV=${REV:-}
mkdir -p $OUT

eval_one() {
  local ck=$1 name=$(basename $1)
  if [ ! -f $OUT/$name.score.json ]; then
    python critic_infer.py --run $RUN --adapter $ck --out $OUT/$name.json ${REV:+--revision $REV} \
      > $OUT/$name.log 2>&1
    python score_critic.py --critic $OUT/$name.json --results $RES --out $OUT/$name.score.json > /dev/null
  fi
  echo "done $name"
}

for g in $(seq 0 $((NGPU - 1))); do
  (
    for ck in $(ls -d $C/lora_v1/checkpoint_* | sort | awk -v g=$g -v n=$NGPU 'NR % n == g'); do
      CUDA_VISIBLE_DEVICES=$g eval_one $ck
    done
  ) &
done
wait

python - "$OUT" <<'EOF'
import json, sys, glob, os
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "checkpoint_*.score.json"))):
    s = json.load(open(f))
    rows.append((os.path.basename(f).split(".")[0], s["exact_match_rate_on_failures"],
                 s["any_match_rate_on_failures"], s["edit_rate_on_failures"],
                 s["edit_rate_on_correct"], s["counts"].get("correct_edited", 0), s["correct_images"]))
print(f"{'checkpoint':18}{'exact':>8}{'any':>8}{'edit|fail':>11}{'edit|correct':>14}")
for n, ex, an, ef, ec, ce, nc in rows:
    print(f"{n:18}{ex:8.3f}{an:8.3f}{ef:11.3f}{ec:9.3f} ({ce}/{nc})")
ok = [r for r in rows if r[4] <= 0.10]
if ok:
    best = max(ok, key=lambda r: (r[1], -int(r[0].split("_")[1])))
    print(f"\nSelected by rule: {best[0]} (exact {best[1]:.3f}, edits {best[5]}/{best[6]} correct images)")
else:
    print("\nNo checkpoint meets edit|correct <= 10%: retrain with --keep-repeat 5 rather than relaxing the rule.")
EOF
