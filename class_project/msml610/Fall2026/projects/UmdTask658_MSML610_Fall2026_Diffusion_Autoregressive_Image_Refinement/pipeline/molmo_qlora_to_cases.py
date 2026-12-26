"""Convert the Molmo QLoRA critic's VAREdit instruction file into benchmark.py / score_critic.py cases.

Input: one JSON line per image with prompt_id, sample_id, prompt, tag, decision (keep|edit),
instruction, source. Only rows whose source is the model itself count as the critic's output:

  molmo_checkpoint_*       -> the critic's decision and instruction, unchanged
  anything else            -> review (original image kept), the same policy every other critic gets
  (e.g. black_image_fallback, manual_invalid_repair: written by a rule or by hand, not by the model)

--keep-fallbacks keeps those rows' instructions instead, for a secondary row that must be labeled
as such. Every source is counted in the printed summary and stored on each case.

  python molmo_qlora_to_cases.py --molmo molmo400_varedit_instructions.jsonl \
      --out $R/oracle/sd15_molmo_qlora400_v1.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--molmo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keep-fallbacks", action="store_true",
                   help="Also use instructions from non-model sources (report as a separate, labeled row)")
    p.add_argument("--expect", type=int, default=2212)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to overwrite {a.out}")
    cases, seen, stats = [], set(), Counter()
    for n, line in enumerate(a.molmo.read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        key = (int(r["prompt_id"]), int(r["sample_id"]))
        if key in seen:
            raise SystemExit(f"Duplicate image {key} on line {n}")
        seen.add(key)
        source = r.get("source", "")
        from_model = source.startswith("molmo_checkpoint")
        raw = str(r.get("decision", "")).strip().lower()
        instruction = (r.get("instruction") or "").strip()
        if (from_model or a.keep_fallbacks) and raw == "edit" and instruction:
            decision, status = "edit", "ok"
        elif (from_model or a.keep_fallbacks) and raw == "keep":
            decision, status, instruction = "keep", "ok", None
        else:
            decision, status, instruction = "review", ("ok" if from_model else f"not_model_output:{source}"), None
        cases.append(dict(prompt_id=key[0], sample_id=key[1], tag=r.get("tag"), original_prompt=r["prompt"],
                          decision=decision, instruction=instruction, status=status, source=source,
                          diagnosis={"decision": decision}))
        stats[f"{source}:{decision}"] += 1
    if len(cases) != a.expect:
        raise SystemExit(f"{len(cases)} images, expected {a.expect}")
    cases.sort(key=lambda c: (c["prompt_id"], c["sample_id"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cases, indent=1) + "\n")
    print(json.dumps(dict(sorted(stats.items())), indent=1))
    print(f"edit {sum(c['decision'] == 'edit' for c in cases)}, keep {sum(c['decision'] == 'keep' for c in cases)}, "
          f"review {sum(c['decision'] == 'review' for c in cases)} -> {a.out}")


if __name__ == "__main__":
    main()