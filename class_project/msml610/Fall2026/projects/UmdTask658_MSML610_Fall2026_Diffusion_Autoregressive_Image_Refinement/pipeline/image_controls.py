"""Image controls for critic experiments: show the critic a blank or a mismatched image.

  real     the image being diagnosed (normal operation)
  blank    a mid-gray image of the same size: the critic sees only the prompt (text-only critic)
  shuffle  an image of a DIFFERENT prompt with the same task tag: realistic but wrong image

Labels and scoring always refer to the real image, so a critic that ignores the image falls to
what the prompt alone predicts. Shuffling is deterministic for a given seed and never pairs an
image with another sample of its own prompt.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

from run_metadata import read_metadata

MODES = ("real", "blank", "shuffle")


def tag_from_image(image_path):
    return read_metadata(Path(image_path).parent.parent).get("tag", "")


def prompt_folder(image_path):
    return Path(image_path).parent.parent.name


def control_images(paths, tags, mode, seed, out_dir):
    """Return the image path to SHOW for each real image path (same order)."""
    if mode not in MODES:
        raise ValueError(f"Unknown image mode {mode}")
    paths = [str(p) for p in paths]
    if mode == "real":
        return paths
    if mode == "blank":
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cache, shown = {}, []
        for p in paths:
            with Image.open(p) as im:
                size = im.size
            if size not in cache:
                blank = out_dir / f"blank_{size[0]}x{size[1]}.png"
                if not blank.exists():
                    Image.new("RGB", size, (128, 128, 128)).save(blank)
                cache[size] = str(blank)
            shown.append(cache[size])
        return shown
    # shuffle: within each tag, map every prompt's images to the next prompt's images (random order)
    rng = random.Random(seed)
    by_tag = defaultdict(lambda: defaultdict(list))
    for i, (p, t) in enumerate(zip(paths, tags)):
        by_tag[t][prompt_folder(p)].append(i)
    shown = [None] * len(paths)
    for t, prompts in by_tag.items():
        order = sorted(prompts)
        if len(order) < 2:
            raise ValueError(f"Tag {t!r} has a single prompt; cannot shuffle without self-pairing")
        rng.shuffle(order)
        for k, prompt in enumerate(order):
            donor = prompts[order[(k + 1) % len(order)]]
            for j, i in enumerate(prompts[prompt]):
                shown[i] = paths[donor[j % len(donor)]]
    return shown