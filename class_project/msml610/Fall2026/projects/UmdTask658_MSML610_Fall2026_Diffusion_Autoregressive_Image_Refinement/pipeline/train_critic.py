"""LoRA fine-tune Qwen3-VL as a structured critic on oracle labels (critic_schema v2).

Labels come from GenEval results on TRAINING images only (e.g. the re-scored pilot TRAIN
split): correct images -> keep; failures -> the oracle edit list. Images whose only issue is
a duplicate detection are skipped (no reliable label). The official GenEval prompts must
never be used here.

--dry-run builds and summarizes the dataset without loading torch (run it first).
Saves LoRA adapters per checkpoint; the base model is never modified.
"""
import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

from critic_schema import RULES_V2, oracle_edits, render
from image_controls import MODES, control_images
from oracle_instructions import parse_reasons


def build_examples(results_path):
    examples, skipped = [], Counter()
    for line in results_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        meta = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
        details = json.loads(r["details"]) if isinstance(r["details"], str) else (r["details"] or {})
        image = Path(r["filename"])
        if not image.exists():
            raise SystemExit(f"Image not found: {image}")
        if r["correct"]:
            target = {"decision": "keep", "edits": []}
        else:
            issues, unparsed = parse_reasons(r["reason"])
            if unparsed:
                skipped["unparsed_reason"] += 1
                continue
            edits = oracle_edits(meta, issues, details)
            if not edits:
                skipped["no_actionable_edit"] += 1
                continue
            target = {"decision": "edit", "edits": edits}
            render(edits)  # Fails loudly on any malformed label.
        examples.append(dict(image=str(image), prompt=r["prompt"], tag=r["tag"],
                             target=json.dumps(target, separators=(", ", ": "))))
    return examples, skipped


def summarize(examples, skipped):
    stats = Counter()
    for ex in examples:
        t = json.loads(ex["target"])
        stats[f"decision:{t['decision']}"] += 1
        stats[f"n_edits:{min(len(t['edits']), 3)}"] += 1
        for e in t["edits"]:
            stats[f"type:{e['type']}"] += 1
    return dict(sorted(stats.items())) | {f"skipped:{k}": v for k, v in skipped.items()}


def messages_for(image, prompt, target=None):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": RULES_V2 + "\nOriginal prompt: " + prompt}]}]
    if target is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return msgs


def encode(processor, ex):
    """Tokenize prompt + target; mask everything except the assistant answer."""
    kwargs = dict(tokenize=True, return_dict=True, return_tensors="pt")
    prompt = processor.apply_chat_template(messages_for(ex["image"], ex["prompt"]), add_generation_prompt=True, **kwargs)
    full = processor.apply_chat_template(messages_for(ex["image"], ex["prompt"], ex["target"]),
                                         add_generation_prompt=False, **kwargs)
    n = prompt["input_ids"].shape[1]
    if not (full["input_ids"][0, :n] == prompt["input_ids"][0]).all():
        raise SystemExit("Chat template prefix mismatch: prompt tokens are not a prefix of the full example")
    labels = full["input_ids"].clone()
    labels[:, :n] = -100
    full["labels"] = labels
    return full


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-results", type=Path, required=True, help="GenEval JSONL of TRAINING images")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--revision", default=None, help="Pin the base model commit (recommended)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--keep-repeat", type=int, default=3, help="Oversample correct images (keep labels)")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--save-every", type=int, default=100, help="Optimizer steps between adapter saves")
    p.add_argument("--max-steps", type=int, default=0, help="Smoke test: stop after N optimizer steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop-at", type=int, default=0,
                   help="Stop after N optimizer steps but keep the full-run LR schedule (unlike --max-steps)")
    p.add_argument("--image-mode", choices=MODES, default="real",
                   help="Control: train on real images, blank images (text-only critic), or shuffled images")
    p.add_argument("--shuffle-seed", type=int, default=0)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"Choose a new output folder: {a.out}")
    if a.keep_repeat < 1 or a.accum < 1:
        raise SystemExit("--keep-repeat and --accum must be >= 1")

    examples, skipped = build_examples(a.train_results)
    if a.image_mode != "real":
        shown = control_images([ex["image"] for ex in examples], [ex["tag"] for ex in examples], a.image_mode,
                               a.shuffle_seed, a.out / "control_images")
        for ex, img in zip(examples, shown):
            ex["source_image"], ex["image"] = ex["image"], img
    stats = summarize(examples, skipped)
    train = [ex for ex in examples
             for _ in range(a.keep_repeat if json.loads(ex["target"])["decision"] == "keep" else 1)]
    print(json.dumps(stats | {"examples_after_keep_repeat": len(train)}, indent=2))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train_examples.jsonl").write_text("".join(json.dumps(e) + "\n" for e in examples))
    if a.dry_run:
        print(f"Dry run: wrote {len(examples)} examples to {a.out / 'train_examples.jsonl'}")
        return

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.manual_seed(a.seed)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        a.model, revision=a.revision, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", low_cpu_mem_usage=True)
    processor = AutoProcessor.from_pretrained(a.model, revision=a.revision)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    # LoRA on the language model only; the vision encoder stays frozen.
    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none",
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable == 0:
        raise SystemExit("LoRA matched no modules; check target_modules against model.named_modules()")
    print(f"Trainable parameters: {trainable / 1e6:.1f}M", flush=True)

    steps_per_epoch = math.ceil(len(train) / a.accum)
    total_steps = a.max_steps or math.ceil(steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    warm = max(1, int(a.warmup * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    config = vars(a) | dict(out=str(a.out), train_results=str(a.train_results.resolve()),
                            train_results_sha256=hashlib.sha256(a.train_results.read_bytes()).hexdigest(),
                            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            base_commit=getattr(model.base_model.model.config, "_commit_hash", None),
                            torch=torch.__version__, transformers=transformers.__version__,
                            gpu=torch.cuda.get_device_name(0), dataset=stats, total_steps=total_steps,
                            trainable_params=trainable, rules=RULES_V2)
    (a.out / "config.json").write_text(json.dumps(config, indent=2, default=str))

    rng = random.Random(a.seed)
    log = (a.out / "losses.jsonl").open("a")
    model.train()
    step, micro, running, start = 0, 0, 0.0, time.time()
    last = min(total_steps, a.stop_at) if a.stop_at else total_steps
    while step < last:
        order = train[:]
        rng.shuffle(order)
        for ex in order:
            batch = encode(processor, ex).to(model.device)
            loss = model(**batch).loss
            (loss / a.accum).backward()
            running += loss.item() / a.accum
            micro += 1
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.write(json.dumps(dict(step=step, loss=running, lr=sched.get_last_lr()[0],
                                      seconds=time.time() - start)) + "\n")
            log.flush()
            if step % 10 == 0:
                print(f"step {step}/{total_steps} loss {running:.4f}", flush=True)
            running = 0.0
            if step % a.save_every == 0 or step == last:
                model.save_pretrained(a.out / f"checkpoint_{step:05d}")
            if step >= last:
                break
    print(f"Done: adapters in {a.out}/checkpoint_*", flush=True)


if __name__ == "__main__":
    main()