"""Build a qualitative comparison figure: one column per example, one row per method.

Row 0 is the original image; each further row is one method's output for the same image, with a
green or red frame for GenEval's verdict (if a results JSONL is given) and the instruction that was
sent to the editor underneath ("kept" when the critic did not edit). Writes a PDF and a PNG.

Pick examples either by hand or automatically:
  --items 12/0 87/3 ...        prompt_id/sample_id of the ORIGINAL image
  --auto N                     N images per task where the original fails and the FIRST --method
                               listed with results repairs it (seeded; say so in the caption)

  python make_qualitative.py --before-run $R/runs/baseline/sd15 \
      --method "Base critic" $R/runs/edit/sd15_qwen_fixed_v1 $R/results/<qwen after>.jsonl \
      --method "Ours" $R/runs/edit/sd15_critic_lora400_v1 $R/results/<ours after>.jsonl \
      --method "Oracle" $R/runs/edit/sd15_oracle_v1 $R/results/<oracle after>.jsonl \
      --items 12/0 87/3 140/1 --out figures/fig_qualitative
"""
import argparse
import json
import random
import textwrap
from collections import defaultdict
from pathlib import Path

from oracle_instructions import image_key
from run_metadata import read_metadata


def verdicts(path):
    return {image_key(json.loads(l)["filename"]): json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before-run", type=Path, required=True)
    p.add_argument("--before-results", type=Path, help="GenEval JSONL of the originals (frames; needed for --auto)")
    p.add_argument("--method", nargs="+", action="append", required=True, metavar="NAME RUN_DIR [RESULTS]",
                   help="Row label, the benchmark.py/edit_diffusers.py output folder, optional GenEval JSONL after editing")
    p.add_argument("--items", nargs="*", default=[], help="prompt_id/sample_id ...")
    p.add_argument("--auto", type=int, default=0, help="Examples per task, chosen at random among repairs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="Output path without extension")
    p.add_argument("--rows-are-examples", action="store_true",
                   help="One row per example (Original | methods across); default is one column per example")
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    before = verdicts(a.before_results) if a.before_results else {}
    methods = []
    for spec in a.method:
        if len(spec) not in (2, 3):
            raise SystemExit("--method takes NAME RUN_DIR [RESULTS]")
        methods.append(dict(name=spec[0], run=Path(spec[1]), results=verdicts(spec[2]) if len(spec) == 3 else {}))

    keys = [tuple(int(x) for x in item.split("/")) for item in a.items]
    if a.auto:
        first = next((m for m in methods if m["results"]), None)
        if not before or first is None:
            raise SystemExit("--auto needs --before-results and a --method with results")
        by_task = defaultdict(list)
        for k, r in sorted(before.items()):
            if not r["correct"] and first["results"][k]["correct"]:
                by_task[r["tag"]].append(k)
        rng = random.Random(a.seed)
        for task in sorted(by_task):
            keys += rng.sample(by_task[task], min(a.auto, len(by_task[task])))
        print(f"auto: repairs by {first['name']}, seed {a.seed}: " + " ".join(f"{p}/{s}" for p, s in keys))
    keys = list(dict.fromkeys(keys))
    if not keys:
        raise SystemExit("Give --items or --auto")

    stages = 1 + len(methods)
    if a.rows_are_examples:
        fig, grid = plt.subplots(len(keys), stages, figsize=(2.3 * stages, 2.5 * len(keys)), squeeze=False)
        cell_ax = lambda example, stage: grid[example][stage]
    else:
        fig, grid = plt.subplots(stages, len(keys), figsize=(2.05 * len(keys), 2.45 * stages), squeeze=False)
        cell_ax = lambda example, stage: grid[stage][example]
    for col, (pid, sid) in enumerate(keys):
        folder = a.before_run / f"{pid:05d}"
        prompt = read_metadata(folder)["prompt"]
        cells = [("Original", folder / "samples" / f"{sid:04d}.png", before.get((pid, sid)), prompt)]
        for m in methods:
            record = json.loads((m["run"] / f"{pid:05d}_{sid:04d}.json").read_text())
            text = record.get("instruction") if record.get("action") == "edited" else "(kept)"
            text = (text or "").replace(" Preserve all unrelated objects, their attributes, and the background.", "")
            cells.append((m["name"], m["run"] / "after" / f"{pid:05d}" / "samples" / f"{sid:04d}.png",
                          m["results"].get((pid, sid)), text))
        for row, (label, path, verdict, text) in enumerate(cells):
            ax = cell_ax(col, row)
            with Image.open(path) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            color = "#888888" if verdict is None else ("#1baf7a" if verdict["correct"] else "#d03b3b")
            for side in ax.spines.values():
                side.set_edgecolor(color); side.set_linewidth(2.5)
            ax.set_xlabel(textwrap.fill(text, 38 if a.rows_are_examples else 34), fontsize=5.6, labelpad=2)
            if a.rows_are_examples:
                if col == 0:
                    ax.set_title(label, fontsize=8, pad=3)       # stage name over each column
                if row == 0:
                    ax.set_ylabel(f"{pid}/{sid}", fontsize=5, color="#999999")
            else:
                if col == 0:
                    ax.set_ylabel(label, fontsize=8)
                if row == 0:
                    ax.set_title(f"{pid}/{sid}", fontsize=5, color="#999999", pad=1.5)
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.4)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(a.out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    print(f"Wrote {a.out.with_suffix('.pdf')} and .png ({len(keys)} examples x {stages} images each)")


if __name__ == "__main__":
    main()