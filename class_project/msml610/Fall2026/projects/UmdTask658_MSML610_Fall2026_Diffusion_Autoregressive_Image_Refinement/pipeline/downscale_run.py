"""Make a 512px copy of a GenEval image run so 1024px generators can be edited by VAREdit-8B-512.

VAREdit-8B-512 outputs 512px images. If kept images stayed at 1024px while edited ones came
back at 512px, resolution would confound every comparison. This writes a NEW run folder in
which every sample is resized once (Lanczos) to --size, keeps each prompt's metadata.jsonl,
and records source and output SHA-256 per image. Score this copy as the generator's baseline,
then run every critic and the editor on it. The source run is never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Source run: <prompt>/metadata.jsonl + samples/*.png")
    p.add_argument("--out", type=Path, required=True, help="New folder for the resized copy")
    p.add_argument("--size", type=int, default=512)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to reuse {a.out}; choose a new folder")
    folders = sorted(f for f in a.run.iterdir() if f.is_dir() and f.name.isdigit())
    if not folders:
        raise SystemExit(f"No prompt folders under {a.run}")

    records, sizes = [], set()
    for folder in folders:
        meta = folder / "metadata.jsonl"
        samples = sorted((folder / "samples").glob("*.png"))
        if not meta.exists() or not samples:
            raise SystemExit(f"Incomplete prompt folder: {folder}")
        target = a.out / folder.name / "samples"
        target.mkdir(parents=True)
        (a.out / folder.name / "metadata.jsonl").write_bytes(meta.read_bytes())
        for sample in samples:
            with Image.open(sample) as im:
                sizes.add(im.size)
                out_im = im.convert("RGB")
                if out_im.size != (a.size, a.size):
                    out_im = out_im.resize((a.size, a.size), Image.Resampling.LANCZOS)
                out_path = target / sample.name
                out_im.save(out_path)
            records.append(dict(prompt=folder.name, sample=sample.name, source_sha256=sha256(sample),
                                output_sha256=sha256(out_path)))
    if any(w != h for w, h in sizes):
        raise SystemExit(f"Non-square source images found: {sorted(sizes)}; resize would distort them")
    (a.out / "downscale_provenance.json").write_text(json.dumps(dict(
        source_run=str(a.run.resolve()), size=a.size, resample="LANCZOS", source_sizes=sorted(map(list, sizes)),
        script_sha256=sha256(Path(__file__)), images=len(records), records=records), indent=1) + "\n")
    print(f"{len(folders)} prompts, {len(records)} images from sizes {sorted(sizes)} -> {a.size}px in {a.out}")


if __name__ == "__main__":
    main()