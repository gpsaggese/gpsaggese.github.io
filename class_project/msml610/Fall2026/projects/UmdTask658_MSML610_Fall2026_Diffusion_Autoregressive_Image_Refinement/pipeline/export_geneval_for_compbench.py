"""Lay out GenEval images (original or edited) for T2I-CompBench's judges: a cross-judge check.

The same GenEval images and edits are re-scored by judges that played no part in labels, oracle
instructions or checkpoint selection: BLIP-VQA (colors, color attribution, and object presence) and
UniDet (position, counting). Prompts are rewritten into the phrasing those judges parse; the judges
themselves are unmodified.

  GenEval tag                 judge folder   prompt given to the judge
  colors, color_attr          color          "a photo of " removed           (BLIP-VQA)
  single_object, two_object   object         "a photo of " removed           (BLIP-VQA)
  position                    spatial        left of -> on the left of, right of -> on the right of,
                                             above -> on the top of, below -> on the bottom of (UniDet)
  counting                    numeracy       "a photo of " removed; only objects in T2I-CompBench's
                                             numeracy object list (its judge cannot parse others) (UniDet)

Writes <out>/<folder>/samples/<prompt>_<index>.png (symlinks) and <out>/<folder>/mapping.json, the same
layout as export_compbench.py, so compare_compbench.py works unchanged. Indices follow sorted
(prompt_id, sample_id), so every condition exported from the same prompts gets the same mapping.

  python export_geneval_for_compbench.py --run runs/baseline/sd15 \
      --compbench-dataset external/T2I-CompBench/examples/dataset --out crossjudge/sd15/original
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from run_metadata import read_metadata

FOLDER = {"colors": "color", "color_attr": "color", "single_object": "object", "two_object": "object",
          "position": "spatial", "counting": "numeracy"}
RELATION = [(" left of ", " on the left of "), (" right of ", " on the right of "),
            (" above ", " on the top of "), (" below ", " on the bottom of ")]


def read_meta(folder):
    return read_metadata(folder)


def judge_prompt(meta, numeracy_objects):
    prompt = meta["prompt"]
    if not prompt.startswith("a photo of "):
        return None, "unexpected_prompt"
    prompt = prompt[len("a photo of "):]
    tag = meta["tag"]
    if tag == "position":
        hits = [new for old, new in RELATION if old in f" {prompt} "]
        if len(hits) != 1:
            return None, "position_unparsed"
        for old, new in RELATION:
            prompt = f" {prompt} ".replace(old, new).strip()
    if tag == "counting":
        noun = prompt.split(" ", 1)[1]
        if noun not in numeracy_objects:
            return None, "counting_object_not_in_judge_list"
    if "_" in prompt or "/" in prompt:
        return None, "bad_filename"
    return prompt, "ok"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="GenEval run folder (original images or benchmark.py after/)")
    p.add_argument("--compbench-dataset", type=Path, required=True, help="T2I-CompBench examples/dataset")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to reuse {a.out}; choose a new folder")
    numeracy_objects = set()
    for line in (a.compbench_dataset / "new_objects.txt").read_text().splitlines():
        if " - " in line:
            numeracy_objects |= {x.strip().lower() for x in line.split(" - ", 1)}
    groups, stats = defaultdict(list), Counter()
    for folder in sorted(a.run.iterdir()):
        if not folder.is_dir() or not folder.name.isdigit():
            continue
        meta = read_meta(folder)
        images = [i for i in sorted((folder / "samples").glob("*.png")) if i.stem.isdigit()]
        prompt, why = judge_prompt(meta, numeracy_objects)
        stats[f"{meta['tag']}:{why}"] += len(images)
        if prompt is None:
            continue
        for image in images:
            groups[FOLDER[meta["tag"]]].append((int(folder.name), int(image.stem), meta["tag"], meta["prompt"],
                                                prompt, image))
    for name, items in sorted(groups.items()):
        samples = a.out / name / "samples"
        samples.mkdir(parents=True)
        mapping = {}
        for idx, (pid, sid, tag, original, prompt, image) in enumerate(sorted(items)):
            (samples / f"{prompt}_{idx:06d}.png").symlink_to(image.resolve())
            mapping[idx] = dict(prompt_id=pid, sample_id=sid, tag=tag, prompt=original, judge_prompt=prompt)
        (a.out / name / "mapping.json").write_text(json.dumps(mapping, indent=1))
        print(f"{name}: {len(items)} images")
    (a.out / "coverage.json").write_text(json.dumps(dict(sorted(stats.items())), indent=1))
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()