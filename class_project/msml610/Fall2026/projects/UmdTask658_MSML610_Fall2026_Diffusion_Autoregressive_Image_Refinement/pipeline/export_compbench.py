"""Lay out a run folder (original images or a benchmark.py `after/` folder) for T2I-CompBench.

T2I-CompBench evaluators read <dir>/samples/<prompt>_<6-digit index>.png and report scores per
index. For every category this writes <out>/<category>/samples/ with symlinks to the images and
<out>/<category>/mapping.json (index -> prompt_id, sample_id). Indices are assigned in sorted
(prompt line, sample) order, so the same images get the same index in every condition; the
comparison script checks that the mappings agree.

  python export_compbench.py --run runs/compbench_sd15 --out compbench_eval/original
  python export_compbench.py --run results/compbench_ours/after --out compbench_eval/ours
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from run_metadata import read_metadata

UNSAFE = str.maketrans({c: "." if c == ":" else "-" for c in '/\\:*?"<>|'})


def file_prompt(prompt):
    """Prompt as it appears in the file name (the judges parse it from there). Some filesystems
    reject ':' etc., e.g. 'reads 11:44.' -> 'reads 11.44.'; '_' would break the judges' split."""
    name = prompt.translate(UNSAFE)
    if "_" in name:
        raise SystemExit(f"Prompt contains '_', which the T2I-CompBench judges cannot parse: {prompt!r}")
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to reuse {a.out}; choose a new folder")
    by_category = defaultdict(list)
    for folder in sorted(a.run.iterdir()):
        if not folder.is_dir() or not folder.name.isdigit():
            continue
        meta = read_metadata(folder)
        if "category" not in meta:
            raise SystemExit(f"{folder} has no T2I-CompBench category; was it made by compbench_prompts.py?")
        for image in sorted((folder / "samples").glob("*.png")):
            if image.stem.isdigit():
                by_category[meta["category"]].append((meta["line"], int(image.stem), int(folder.name),
                                                      meta["prompt"], image))
    if not by_category:
        raise SystemExit(f"No images found under {a.run}")
    for category, items in sorted(by_category.items()):
        samples = a.out / category / "samples"
        samples.mkdir(parents=True)
        mapping = {}
        for idx, (line, sid, pid, prompt, image) in enumerate(sorted(items)):
            (samples / f"{file_prompt(prompt)}_{idx:06d}.png").symlink_to(image.resolve())
            mapping[idx] = dict(prompt_id=pid, sample_id=sid, line=line, prompt=prompt)
        (a.out / category / "mapping.json").write_text(json.dumps(mapping, indent=1))
        print(f"{category}: {len(items)} images -> {samples}")


if __name__ == "__main__":
    main()