"""Find images the base critic did not fix but the fine-tuned critic did, and lay them out for picking.

Candidates: the original image fails GenEval, the base critic's edited result still fails, and the
fine-tuned critic's edited result passes (same editor, same original image). Each candidate is
labeled by what the base critic did:
  kept      the base critic judged the image correct (missed the error)
  review    the base critic deferred (no edit)
  edited    the base critic edited, but the result still fails (wrong or unusable instruction)

Writes <out>/index.html (original | base critic | fine-tuned critic, both instructions, grouped by
task and reason; opens offline) and <out>/candidates.csv. Pass the IDs you choose to
make_qualitative.py --items.

  python select_contrast.py --before-run $R/runs/baseline/sd15 \
      --before-results $R/results/sd15_baseline_retry1.jsonl \
      --base $R/runs/edit/sd15_qwen_fixed_v1 $R/results/<qwen after>.jsonl \
      --ours $R/runs/edit/sd15_critic_lora400_v1 $R/results/<ours after>.jsonl \
      --per-group 12 --out $R/contrast_sd15
"""
import argparse
import csv
import html
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from oracle_instructions import image_key
from run_metadata import read_metadata

SUFFIX = " Preserve all unrelated objects, their attributes, and the background."


def verdicts(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[image_key(r["filename"])] = r
    return out


def record(run, key):
    path = Path(run) / f"{key[0]:05d}_{key[1]:04d}.json"
    if not path.exists():
        raise SystemExit(f"Missing benchmark record {path}")
    return json.loads(path.read_text())


def what_happened(rec):
    if rec.get("action") == "edited":
        return "edited", (rec.get("instruction") or "").replace(SUFFIX, "")
    decision = rec.get("decision", "keep")
    return ("review" if decision == "review" else "kept"), ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before-run", type=Path, required=True)
    p.add_argument("--before-results", type=Path, required=True)
    p.add_argument("--base", nargs=2, required=True, metavar=("RUN_DIR", "RESULTS"), help="Base critic run and GenEval JSONL")
    p.add_argument("--ours", nargs=2, required=True, metavar=("RUN_DIR", "RESULTS"), help="Fine-tuned critic run and GenEval JSONL")
    p.add_argument("--per-group", type=int, default=12, help="Max examples shown per (task, reason); 0 = all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to reuse {a.out}; choose a new folder")
    before, base, ours = verdicts(a.before_results), verdicts(a.base[1]), verdicts(a.ours[1])
    if not (set(before) == set(base) == set(ours)):
        raise SystemExit("The three results files cover different images")

    groups, totals = defaultdict(list), Counter()
    for key in sorted(before):
        if before[key]["correct"] or base[key]["correct"] or not ours[key]["correct"]:
            continue
        base_rec, ours_rec = record(a.base[0], key), record(a.ours[0], key)
        reason, base_text = what_happened(base_rec)
        _, ours_text = what_happened(ours_rec)
        tag = before[key]["tag"]
        groups[(tag, reason)].append(dict(key=key, tag=tag, reason=reason, prompt=before[key]["prompt"],
                                          base_instruction=base_text, ours_instruction=ours_text,
                                          base_after_reason=base[key].get("reason", "")))
        totals[(tag, reason)] += 1
    if not groups:
        raise SystemExit("No images where the base critic fails and the fine-tuned critic succeeds")

    rng = random.Random(a.seed)
    shown = []
    for g in sorted(groups):
        items = groups[g]
        if a.per_group and len(items) > a.per_group:
            items = sorted(rng.sample(items, a.per_group), key=lambda x: x["key"])
        shown += items

    (a.out / "img").mkdir(parents=True)
    with (a.out / "candidates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "task", "base_critic", "prompt", "base_instruction", "ours_instruction"])
        for g in sorted(groups):
            for it in groups[g]:
                w.writerow([f"{it['key'][0]}/{it['key'][1]}", it["tag"], it["reason"], it["prompt"],
                            it["base_instruction"], it["ours_instruction"]])

    cards, section = [], None
    for it in shown:
        pid, sid = it["key"]
        name = f"{pid:05d}_{sid:04d}"
        srcs = [a.before_run / f"{pid:05d}" / "samples" / f"{sid:04d}.png",
                Path(a.base[0]) / "after" / f"{pid:05d}" / "samples" / f"{sid:04d}.png",
                Path(a.ours[0]) / "after" / f"{pid:05d}" / "samples" / f"{sid:04d}.png"]
        for label, src in zip(("orig", "base", "ours"), srcs):
            shutil.copyfile(src.resolve(), a.out / "img" / f"{name}_{label}.png")
        g = (it["tag"], it["reason"])
        if g != section:
            section = g
            cards.append(f"<h2>{html.escape(g[0])} &middot; base critic {g[1]} "
                         f"<small>({totals[g]} images{', showing ' + str(min(totals[g], a.per_group)) if a.per_group else ''})</small></h2>")
        base_txt = html.escape(it["base_instruction"]) if it["reason"] == "edited" else f"<i>{it['reason']}</i>"
        cards.append(f"""<section><div class="id">{pid}/{sid}</div><div class="prompt">{html.escape(it['prompt'])}</div>
<div class="row"><figure><img loading="lazy" src="img/{name}_orig.png"><figcaption>Original (fails)</figcaption></figure>
<figure><img loading="lazy" src="img/{name}_base.png"><figcaption class="bad">Base critic (still fails): {base_txt}</figcaption></figure>
<figure><img loading="lazy" src="img/{name}_ours.png"><figcaption class="good">Fine-tuned critic (passes): {html.escape(it['ours_instruction'])}</figcaption></figure></div></section>""")

    summary = " &middot; ".join(f"{t} / {r}: {n}" for (t, r), n in sorted(totals.items()))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Contrast examples</title><style>
body{{margin:0;font:14px/1.4 system-ui,sans-serif;background:#fafaf8;color:#111}}main{{max-width:1150px;margin:0 auto;padding:16px}}
h1{{font-size:20px}}h2{{font-size:16px;margin:28px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}}small{{color:#777;font-weight:400}}
section{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 12px;margin:10px 0}}.id{{color:#888;font-size:12px}}
.prompt{{font-size:16px;margin:2px 0 8px}}.row{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}}figure{{margin:0}}
img{{width:100%;border-radius:4px;border:1px solid #ddd;background:#eee}}figcaption{{font-size:12px;margin-top:4px}}
.bad{{color:#b3261e}}.good{{color:#146c43}}@media(max-width:700px){{.row{{grid-template-columns:1fr}}}}</style></head>
<body><main><h1>Base critic fails, fine-tuned critic succeeds (same editor)</h1>
<p>{sum(totals.values())} images in total. {summary}. Full list in candidates.csv. Note the IDs (prompt/sample) you want and pass them to make_qualitative.py --items.</p>
{''.join(cards)}</main></body></html>"""
    (a.out / "index.html").write_text(page)
    print(f"{sum(totals.values())} images where the base critic fails and ours succeeds:")
    for (t, r), n in sorted(totals.items()):
        print(f"  {t:14s} base critic {r:7s} {n}")
    print(f"Showing {len(shown)} -> {a.out / 'index.html'}; all in {a.out / 'candidates.csv'}")


if __name__ == "__main__":
    main()