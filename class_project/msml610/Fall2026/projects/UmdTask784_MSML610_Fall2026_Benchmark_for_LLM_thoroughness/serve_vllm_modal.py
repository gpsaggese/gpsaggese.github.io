"""
Serve an open-weight model with vLLM on Modal, for the A1b runs through the
`openai_compatible` backend of `llm_client`.

A preset picks the model, the GPU and the context length the server allows.
Pick it with `THOROUGHNESS_VLLM_PRESET` (`small` or `mid`) when deploying;
each preset is its own Modal app, so both can be up at once.

Deploy one (the first start downloads the weights into a Modal Volume):

> THOROUGHNESS_VLLM_PRESET=small modal deploy serve_vllm_modal.py

Print and save what was served (model id and revision, vLLM version, GPU,
the exact `vllm serve` command and the URL), for the shared Drive folder:

> THOROUGHNESS_VLLM_PRESET=small python serve_vllm_modal.py \
    --out results/a1b/serving_small.json

Stop it when the runs are done, so it does not use credits while idle:

> modal app stop thoroughness-vllm-small

The server keeps Modal's proxy authentication on: requests need a Modal
Proxy Auth Token sent as `Authorization: Bearer wk-<id>.ws-<secret>`, which
is what `llm_client` sends when `THOROUGHNESS_OPENAI_COMPAT_API_KEY` holds
`wk-<id>.ws-<secret>`. `THOROUGHNESS_OPENAI_COMPAT_BASE_URL` is the URL
printed by `modal deploy` followed by `/v1`.

Import as:

import serve_vllm_modal as servvllm
"""

import argparse
import json
import os
import pathlib
import re
import subprocess
from typing import Any, Dict, List, Optional

import modal

# Model, GPU and the most tokens (prompt plus answer) the server accepts.
# A1b prompts are at most about 100K Anthropic tokens and the answer at
# most 16K, so a 131,072-token window is enough; both models' cards list a
# native context of 262,144 tokens.
PRESETS: Dict[str, Dict[str, Any]] = {
    # About 8 GB of weights and about 19 GB of KV cache at 131,072 tokens.
    "small": {
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "gpu": "H100",
        "max_model_len": 131072,
    },
    # About 61 GB of weights in bf16 plus the KV cache: an 80 GB GPU is too
    # tight for a 131,072-token window, so use an H200 (141 GB).
    "mid": {
        "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "gpu": "H200",
        "max_model_len": 131072,
    },
}
# The vLLM / transformers / CUDA image combination Modal's vLLM example runs.
VLLM_VERSION = "0.21.0"
TRANSFORMERS_VERSION = "5.8.1"
CUDA_IMAGE = "nvidia/cuda:12.9.0-devel-ubuntu22.04"

PRESET_NAME = os.environ.get("THOROUGHNESS_VLLM_PRESET", "small")
if PRESET_NAME not in PRESETS:
    raise ValueError(
        f"THOROUGHNESS_VLLM_PRESET='{PRESET_NAME}', expected one of {sorted(PRESETS)}"
    )
PRESET = PRESETS[PRESET_NAME]
# A Hugging Face commit, or a branch name that `serving_record()` resolves
# to the commit that was downloaded.
REVISION = os.environ.get("THOROUGHNESS_VLLM_REVISION", "main")
APP_NAME = f"thoroughness-vllm-{PRESET_NAME}"
PORT = 8000
MINUTES = 60
HF_CACHE = "/root/.cache/huggingface"

image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}"
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
hf_cache_vol = modal.Volume.from_name(
    "huggingface-cache", create_if_missing=True
)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)
# The container re-imports this file, so it needs the same preset.
_ENV = {
    "THOROUGHNESS_VLLM_PRESET": PRESET_NAME,
    "THOROUGHNESS_VLLM_REVISION": REVISION,
    # Keep compiled Triton kernels on the vLLM cache volume across starts.
    "TRITON_CACHE_DIR": "/root/.cache/vllm/triton",
}

app = modal.App(APP_NAME)


def serve_command() -> List[str]:
    """
    Return the `vllm serve` command of the preset.

    Sampling settings are the model's own (its `generation_config.json`),
    since `llm_client` sends none, as with the API models.
    """
    return [
        "vllm",
        "serve",
        PRESET["model"],
        "--revision",
        REVISION,
        "--served-model-name",
        PRESET["model"],
        "--max-model-len",
        str(PRESET["max_model_len"]),
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--uvicorn-log-level=info",
    ]


@app.server(
    image=image,
    gpu=PRESET["gpu"],
    env=_ENV,
    volumes={HF_CACHE: hf_cache_vol, "/root/.cache/vllm": vllm_cache_vol},
    port=PORT,
    # The first start downloads the weights (about 61 GB for `mid`), and
    # vLLM's first warm-up of the `mid` MoE model compiles GPU kernels for
    # about 25 minutes.
    startup_timeout=60 * MINUTES,
    # Kernel compiles use the CPU: the default share makes them crawl.
    cpu=8.0,
    # Stay up between calls of a run, then stop paying.
    scaledown_window=20 * MINUTES,
    # One GPU at most: the runner sends one call at a time.
    max_containers=1,
    target_concurrency=4,
)
class Server:
    @modal.enter()
    def start(self) -> None:
        cmd = serve_command()
        print(*cmd)
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self) -> None:
        self.process.terminate()


@app.function(
    image=modal.Image.debian_slim(), env=_ENV, volumes={HF_CACHE: hf_cache_vol}
)
def resolved_revision() -> Optional[str]:
    """
    Return the Hugging Face commit of the downloaded weights, or None.
    """
    if re.fullmatch(r"[0-9a-f]{40}", REVISION):
        return REVISION
    repo = "models--" + PRESET["model"].replace("/", "--")
    ref = pathlib.Path(HF_CACHE) / "hub" / repo / "refs" / REVISION
    return ref.read_text().strip() if ref.exists() else None


def serving_record() -> Dict[str, Any]:
    """
    Return what the deployed preset serves, for the record of the run.

    Needs the app deployed; the revision is known once the server started
    at least once.
    """
    server = modal.Server.from_name(APP_NAME, "Server")
    revision_fn = modal.Function.from_name(APP_NAME, "resolved_revision")
    return {
        "preset": PRESET_NAME,
        "app": APP_NAME,
        "model": PRESET["model"],
        "revision": REVISION,
        "revision_commit": revision_fn.remote(),
        "vllm_version": VLLM_VERSION,
        "transformers_version": TRANSFORMERS_VERSION,
        "cuda_image": CUDA_IMAGE,
        "gpu": PRESET["gpu"],
        "max_model_len": PRESET["max_model_len"],
        "command": " ".join(serve_command()),
        "url": server.get_url(),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=None, help="JSON file to write")
    args = parser.parse_args()
    record = serving_record()
    text = json.dumps(record, indent=1)
    print(text)
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    _main()
