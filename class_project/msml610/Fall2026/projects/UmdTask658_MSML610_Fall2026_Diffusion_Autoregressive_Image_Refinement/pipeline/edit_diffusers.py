"""Apply the same critic/oracle cases with a diffusers image editor instead of VAREdit.

Reads exactly the case files benchmark.py reads (--mode qwen semantics: edit / keep / review)
and writes the same layout (<out>/after/<prompt>/samples/<sample>.png plus one record per
image), so evaluate.py --before-results and compare_runs.py work unchanged.
Keep/review images are symlinked originals. Every edited output is resized back to the
source image's size, so kept and edited images always share one resolution.
Resumable with --resume; settings and cases must match the interrupted run.

Editors:
  kontext              black-forest-labs/FLUX.1-Kontext-dev  (FluxKontextPipeline; gated)
  qwen-image-edit      Qwen/Qwen-Image-Edit                  (QwenImageEditPipeline, Aug 2025)
  qie2511              Qwen/Qwen-Image-Edit-2511             (QwenImageEditPlusPipeline; 40 steps, true CFG 4)
  qie2511-lightning    same model + lightx2v 4-step Lightning LoRA (4 steps, no CFG; about 20x faster)

One GPU: --offload model keeps only the active component (text encoder, transformer or VAE)
on the GPU. Qwen-Image-Edit-2511's 20B transformer is about 41 GB in bf16, so it fits on one
48 GB A6000 this way. The job then needs about 64 GB of CPU RAM (ask Slurm for --mem=96G).
"""
import math
import argparse
import json
import os
import time
from pathlib import Path

from benchmark import make_cases, read_metadata

EDITORS = {
    "kontext": dict(repo="black-forest-labs/FLUX.1-Kontext-dev", pipeline="FluxKontextPipeline",
                    call=dict(guidance_scale=2.5, num_inference_steps=28)),
    "qwen-image-edit": dict(repo="Qwen/Qwen-Image-Edit", pipeline="QwenImageEditPipeline",
                            call=dict(true_cfg_scale=4.0, negative_prompt=" ", num_inference_steps=50)),
    # Settings from the Qwen-Image-Edit-2511 model card.
    "qie2511": dict(repo="Qwen/Qwen-Image-Edit-2511", pipeline="QwenImageEditPlusPipeline", image_list=True,
                    call=dict(true_cfg_scale=4.0, negative_prompt=" ", guidance_scale=1.0, num_inference_steps=40)),
    # 4-step distilled LoRA; scheduler config from the Qwen-Image-Lightning README. CFG off (true_cfg_scale=1).
    "qie2511-lightning": dict(repo="Qwen/Qwen-Image-Edit-2511", pipeline="QwenImageEditPlusPipeline", image_list=True,
                              lora=dict(repo="lightx2v/Qwen-Image-Edit-2511-Lightning",
                                        weight_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
                              scheduler=dict(base_image_seq_len=256, base_shift=math.log(3), invert_sigmas=False,
                                             max_image_seq_len=8192, max_shift=math.log(3), num_train_timesteps=1000,
                                             shift=1.0, shift_terminal=None, stochastic_sampling=False,
                                             time_shift_type="exponential", use_beta_sigmas=False,
                                             use_dynamic_shifting=True, use_exponential_sigmas=False,
                                             use_karras_sigmas=False),
                              call=dict(true_cfg_scale=1.0, negative_prompt=" ", guidance_scale=1.0, num_inference_steps=4)),
}
SEED = 42


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--editor", choices=sorted(EDITORS), required=True)
    p.add_argument("--cases", type=Path, required=True, help="Complete case JSON (same file given to benchmark.py)")
    p.add_argument("--run", type=Path, required=True, help="Folder of original images")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--revision", default=None, help="Pin the editor's model commit")
    p.add_argument("--device-map", default="balanced",
                   help="diffusers device_map; 'balanced' spreads the editor over all visible GPUs")
    p.add_argument("--offload", choices=["none", "model"], default="none",
                   help="'model': one GPU, components moved to the GPU only while in use (ignores --device-map)")
    p.add_argument("--limit", type=int, default=0, help="Smoke test: stop after N edited images")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    source_run, out = a.run.resolve(), a.out.resolve()
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise SystemExit(f"Output directory is not empty: {out}. Use --resume to continue an interrupted run.")

    originals = {}
    for image in sorted(source_run.glob("*/samples/*.png")):
        if image.parent.parent.name.isdigit() and image.stem.isdigit():
            originals[(int(image.parent.parent.name), int(image.stem))] = image
    if not originals:
        raise SystemExit(f"No source images found: {source_run}")
    cases = make_cases("qwen", json.loads(a.cases.read_text()), originals)
    spec = EDITORS[a.editor]

    os.environ.setdefault("HF_HOME", "/fs/nexus-scratch/vyomwal5/.cache/huggingface")
    pipe = torch = None
    settings = dict(editor=a.editor, model=spec["repo"], revision=a.revision, call=spec["call"], seed=SEED,
                    lora=spec.get("lora"),
                    source_run=str(source_run), cases_file=str(a.cases.resolve()), resize_to_source=True)
    if any(c["decision"] == "edit" for c in cases):
        import diffusers
        import torch
        cls = getattr(diffusers, spec["pipeline"], None)
        if cls is None:
            raise SystemExit(f"diffusers {diffusers.__version__} has no {spec['pipeline']}; upgrade diffusers")
        placement = "model CPU offload (one GPU)" if a.offload == "model" else f"device_map={a.device_map}"
        print(f"Loading {spec['repo']} with {placement}", flush=True)
        kwargs = dict(revision=a.revision, torch_dtype=torch.bfloat16)
        if a.offload == "none":
            kwargs["device_map"] = a.device_map
        if spec.get("scheduler"):
            kwargs["scheduler"] = diffusers.FlowMatchEulerDiscreteScheduler.from_config(spec["scheduler"])
        pipe = cls.from_pretrained(spec["repo"], **kwargs)
        if spec.get("lora"):
            pipe.load_lora_weights(spec["lora"]["repo"], weight_name=spec["lora"]["weight_name"])
            pipe.fuse_lora()
        if a.offload == "model":
            pipe.enable_model_cpu_offload()
        pipe.set_progress_bar_config(disable=True)
        settings.update(diffusers=diffusers.__version__, torch=torch.__version__,
                        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                        model_commit=getattr(pipe.config, "_commit_hash", None) or a.revision)

    out.mkdir(parents=True, exist_ok=True)
    settings_path, cases_path = out / "settings.json", out / "cases.json"
    fixed = ["editor", "model", "revision", "call", "seed", "lora", "source_run", "resize_to_source"]
    if a.resume and settings_path.exists():
        old = json.loads(settings_path.read_text())
        changed = {k: (old.get(k), settings.get(k)) for k in fixed if old.get(k) != settings.get(k)}
        if changed:
            raise SystemExit(f"Cannot resume: settings changed {changed}")
        if json.loads(cases_path.read_text()) != cases:
            raise SystemExit("Cannot resume: cases differ from the interrupted run")
    settings_path.write_text(json.dumps(settings, indent=2))
    cases_path.write_text(json.dumps(cases, indent=2))

    edited = 0
    for case in cases:
        pid, sid = case["prompt_id"], case["sample_id"]
        record_path = out / f"{pid:05d}_{sid:04d}.json"
        if record_path.exists():
            continue
        source = originals[(pid, sid)]
        metadata = read_metadata(source.parent.parent)
        target = out / "after" / f"{pid:05d}"
        (target / "samples").mkdir(parents=True, exist_ok=True)
        (target / "metadata.jsonl").write_text(json.dumps(metadata) + "\n")
        output_image = target / "samples" / f"{sid:04d}.png"
        if output_image.is_symlink() or output_image.exists():
            output_image.unlink()
        if case["decision"] != "edit":
            output_image.symlink_to(source)
            seconds, action = 0.0, "retained_original"
        else:
            if a.limit and edited >= a.limit:
                break
            from PIL import Image
            with Image.open(source) as im:
                image = im.convert("RGB")
            start = time.perf_counter()
            with torch.inference_mode():
                result = pipe(image=[image] if spec.get("image_list") else image, prompt=case["instruction"],
                              generator=torch.Generator("cpu").manual_seed(SEED), **spec["call"]).images[0]
            seconds, action = time.perf_counter() - start, "edited"
            if result.size != image.size:
                result = result.resize(image.size, Image.Resampling.LANCZOS)
            result.save(output_image)
            edited += 1
        record_path.write_text(json.dumps(dict(**case, action=action, source=str(source),
                                               prompt=metadata["prompt"], seconds=seconds), indent=2))
        print(f"{pid}/{sid}: {action}, {seconds:.2f}s", flush=True)
    print(f"{'Smoke test stopped' if a.limit and edited >= a.limit else 'Complete'}. Evaluate: {out / 'after'}")


if __name__ == "__main__":
    main()
