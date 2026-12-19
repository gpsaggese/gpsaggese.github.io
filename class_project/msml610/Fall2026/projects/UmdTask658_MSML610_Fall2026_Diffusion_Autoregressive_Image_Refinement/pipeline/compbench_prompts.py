"""Write T2I-CompBench validation prompts as generate.py metadata (one JSON object per line).

Each row keeps the category and the line number in the original prompt file, so edited images
can be exported back into T2I-CompBench's file layout and scored by its own evaluators
(BLIP-VQA for color, UniDet for spatial and numeracy). Nothing here uses GenEval.

  python compbench_prompts.py --dataset-dir external/T2I-CompBench/examples/dataset \
      --out data/compbench/metadata.jsonl
"""
import argparse
import json
from pathlib import Path

CATEGORIES = ("color", "spatial", "numeracy")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, required=True, help="T2I-CompBench examples/dataset folder")
    p.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    p.add_argument("--split", default="val", help="Prompt file suffix: <category>_<split>.txt")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to overwrite {a.out}")
    rows = []
    for category in a.categories:
        lines = (a.dataset_dir / f"{category}_{a.split}.txt").read_text().splitlines()
        for i, prompt in enumerate(lines):
            prompt = prompt.strip()
            if not prompt:
                raise SystemExit(f"Empty prompt at {category}_{a.split}.txt line {i + 1}")
            if "_" in prompt or "/" in prompt:
                raise SystemExit(f"Prompt breaks T2I-CompBench file naming: {prompt!r}")
            rows.append(dict(prompt=prompt, tag=f"compbench_{category}", category=category, line=i))
        print(f"{category}: {len(lines)} prompts")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"Wrote {len(rows)} prompts to {a.out}")


if __name__ == "__main__":
    main()