#!/bin/bash
# Reproduce Table 1 of the LEDGE paper (SD1.5, VAREdit, 2,212 GenEval test images).
#
#   bash scripts/reproduce_table1.sh            # fast: recompute Table 1 from the released GenEval results (CPU, seconds)
#   bash scripts/reproduce_table1.sh rescore    # full: re-run GenEval on every released edited image, then build Table 1
#
# Data comes from one of:
#   HF_DATASET=<user>/<dataset>   download the released results and edited images from Hugging Face into $DATA
#   DATA=<folder>                 an existing copy laid out as  results/*.jsonl  and  runs/edit/<run>/after/
#                                 (on Nexus: DATA=/fs/nexus-scratch/vyomwal5/dfar_results)
# The rescore mode also needs the official GenEval checkout, its Python and the detector weights:
#   GENEVAL_REPO, GENEVAL_PYTHON, DETECTOR_DIR   (same values as every other GenEval run in this repo)
#
# Output: table1/table1.json (full report) and a printed table: macro, micro, repairs, regressions
# and exact McNemar p against the original images and against the baseline critic.
set -euo pipefail

MODE=${1:-score}
cd "$(dirname "$0")/.."
DATA=${DATA:-data/release}
OUT=${OUT:-table1}
mkdir -p "$OUT"

# Table 1 rows: name | GenEval results JSONL (under $DATA/results) | edited-image run (under $DATA/runs/edit)
# Edit this list if a row's file name differs on your copy; missing rows are skipped with a warning.
ROWS="
qwen     sd15_qwen_fixed_after_v1.jsonl      sd15_qwen_fixed_v1
zeroshot sd15_zeroshot_after_v1.jsonl        sd15_zeroshot_todo_v1
molmo    sd15_molmo_rules_after_v2.jsonl     sd15_molmo_rules_v2
molmo_ql sd15_molmo_qlora400_after_v1.jsonl  sd15_molmo_qlora400_v1
ours     sd15_critic_lora400_after_v1.jsonl  sd15_critic_lora400_v1
oracle   sd15_oracle_after_v1.jsonl          sd15_oracle_v1
"
BEFORE=$DATA/results/sd15_baseline_retry1.jsonl

# 1. Fetch the released data if asked.
if [ -n "${HF_DATASET:-}" ]; then
  if command -v hf >/dev/null; then
    hf download "$HF_DATASET" --repo-type dataset --local-dir "$DATA"
  else
    python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], repo_type='dataset', local_dir=sys.argv[2])" "$HF_DATASET" "$DATA"
  fi
fi
[ -f "$BEFORE" ] || { echo "Missing $BEFORE. Set DATA to a folder with results/ and runs/edit/, or set HF_DATASET." >&2; exit 1; }

# 2. Optionally re-score every edited run with the official GenEval evaluator.
#    evaluate.py scores only the edited images; merge_full fills in the untouched originals,
#    so every row covers the same 2,212 images.
merge_full() {  # before.jsonl edited.jsonl out.jsonl
  python - "$1" "$2" "$3" <<'PY'
import json, sys
from pathlib import Path
def key(r):
    f = Path(r["filename"]); return int(f.parent.parent.name), int(f.stem)
def rows(p):
    return {key(json.loads(l)): l for l in Path(p).read_text().splitlines() if l.strip()}
before, edited = rows(sys.argv[1]), rows(sys.argv[2])
assert set(edited) <= set(before), "edited images missing from the original run"
Path(sys.argv[3]).write_text("\n".join({**before, **edited}[k] for k in sorted(before)) + "\n")
print(f"{sys.argv[3]}: {len(edited)} edited + {len(before) - len(edited)} kept = {len(before)} images")
PY
}

METHODS=()
while read -r NAME FILE RUN; do
  [ -z "$NAME" ] && continue
  if [ "$MODE" = rescore ]; then
    : "${GENEVAL_REPO:?export GENEVAL_REPO}" "${GENEVAL_PYTHON:?export GENEVAL_PYTHON}" "${DETECTOR_DIR:?export DETECTOR_DIR}"
    IMG=$DATA/runs/edit/$RUN/after
    if [ ! -d "$IMG" ]; then echo "WARNING: no edited images for $NAME ($IMG), skipped" >&2; continue; fi
    EDITED=$OUT/${NAME}_edited.jsonl
    [ -f "$EDITED" ] || python evaluate.py --run "$IMG" --geneval-repo "$GENEVAL_REPO" \
      --geneval-python "$GENEVAL_PYTHON" --detector-dir "$DETECTOR_DIR" --before-results "$BEFORE" --out "$EDITED"
    RES=$OUT/${NAME}_full.jsonl
    [ -f "$RES" ] || merge_full "$BEFORE" "$EDITED" "$RES"
  else
    RES=$DATA/results/$FILE
    if [ ! -f "$RES" ]; then echo "WARNING: no results for $NAME ($RES), skipped" >&2; continue; fi
  fi
  METHODS+=(--method "$NAME" "$RES")
done <<< "$ROWS"

[ ${#METHODS[@]} -gt 0 ] || { echo "No Table 1 rows found." >&2; exit 1; }
BASE=(); printf '%s\n' "${METHODS[@]}" | grep -qx qwen && BASE=(--baseline qwen)
ORC=();  printf '%s\n' "${METHODS[@]}" | grep -qx oracle && ORC=(--oracle oracle)

# 3. Table 1: scores, paired repairs/regressions and exact McNemar p-values.
rm -f "$OUT/table1.json"
python paper_checks.py --before "$BEFORE" "${METHODS[@]}" "${BASE[@]}" "${ORC[@]}" --out "$OUT/table1.json" > /dev/null
python - "$OUT/table1.json" <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))["all"]
print(f"\n{'Row':<10}{'Macro':>7}{'Micro':>7}{'Repairs':>9}{'Regr.':>7}{'p vs orig':>11}{'p vs base':>11}")
o = t.pop("original"); print(f"{'original':<10}{o['macro']:>7.1f}{o['micro']:>7.1f}")
for name, r in t.items():
    v, b = r["vs_original"], r.get("vs_baseline")
    print(f"{name:<10}{r['macro']:>7.1f}{r['micro']:>7.1f}{v['repairs']:>9}{v['regressions']:>7}{v['p']:>11.1e}"
          + (f"{b['p']:>11.1e}" if b else f"{'':>11}"))
print(f"\nFull report: {sys.argv[1]}")
PY
