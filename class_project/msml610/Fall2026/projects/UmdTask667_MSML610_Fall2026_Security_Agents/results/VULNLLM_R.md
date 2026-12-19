# VulnLLM-R-7B: local run

- VulnLLM-R is a 7B reasoning model fine-tuned for vulnerability detection
  (Qwen2.5-7B-Instruct base, UCSB, [paper](https://arxiv.org/abs/2512.07533))
- We run the model alone, as the "fine-tuned security model" agent
  - Not run: the repo-level agent scaffold of the authors, whose launch is not
    documented in their READMEs
  - It runs locally in `llama-server` (llama.cpp), so it needs no API key and
    has no rate limit

## What was run

| Item                  | Value                                                                         |
| :-------------------- | :---------------------------------------------------------------------------- |
| Weights               | `Virtue-AI-HUB/VulnLLM-R-7B` at `8cd13d7a35f13b187102dba166413d4450836a40`    |
| Name before the move  | `UCSB-SURFI/VulnLLM-R-7B` (Hugging Face redirects it)                         |
| Weights license       | Apache-2.0; no Hugging Face token needed                                      |
| File served           | `third_party/models/vulnllm-r-7b-q8_0.gguf`, 8,098,525,824 bytes              |
| SHA-256 of the file   | `84e5d5b2c13accd11ab5f7e30f09caf7e1ecec63505678059b4721caf71acd9f`            |
| llama.cpp             | `0ec4027a2a0183de87c007069adddc06e665f7de`, Metal, `llama-server`             |
| Prompt                | `reasoning_user_prompt` of `ucsb-mlsec/VulnLLM-R` at `5357371` (MIT)          |
| Sampling              | Temperature 0, `--max_tokens 8192`, no system prompt, no CWE policy           |
| Hardware              | Apple M2 Max, 32 GB, about 27 tokens/s                                        |

- Prompt: one user message, filled like the authors' `vulscan/test/test.py` does
  for this model without `--use_policy`
  - Their CWE policy lists the true CWE of each test sample, so a blind benchmark
    cannot use it
- Answer format: reasoning in `<think>...</think>`, then `## Final Answer`,
  `#judge: yes|no`, `#type: CWE-xx`
  - `vulnllm_lib.parse_answer()` follows the authors' `extract_answer()`: it reads
    after the last `## Final Answer` and needs exactly one of `yes` and `no`
- Two configs, stored as two runs of the agent `vulnllm_r`:
  - `r1`: the authors' prompt; no line, so snippet-level metrics only
  - `line_r1`: adds numbered lines and a `#line: <number>` constraint to the
    prompt; the model was not trained to give a line, so read it as a separate
    config
- A snippet with no valid verdict (e.g., cut at 8192 tokens) is left out of the
  scored snippets and counted in `n_parse_errors`; it is never counted as safe

## Limits to keep in mind

- The file is a Q8_0 quantization (8-bit weights, about half the size of bf16),
  not the bf16 weights the authors used with vLLM
  - The Qwen prompting runs used Q4_K_M, so the quantization differs between
    those runs and this one
- One run per config on 62 snippets: differences of a few points are noise
- VulnLLM-R was trained on Python and on public CVE data, so the 12 real CVE
  pairs (Django, Jinja, requests, ...) may be data it has seen

## Recreate the native dependencies

After creating the venv of the README (the commands below use it):

```bash
# Build the server at the pinned revision.
git clone https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
git -C third_party/llama.cpp checkout 0ec4027a2a0183de87c007069adddc06e665f7de
uv pip install cmake "huggingface_hub"
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build third_party/llama.cpp/build --target llama-server -j 8

# Download the weights (about 15 GB). Repeat --exclude: it takes one pattern.
hf download Virtue-AI-HUB/VulnLLM-R-7B \
  --revision 8cd13d7a35f13b187102dba166413d4450836a40 \
  --local-dir third_party/models/VulnLLM-R-7B \
  --exclude "training_args.bin" --exclude "*.png" --exclude "trainer_*" \
  --exclude "all_results.json" --exclude "train_results.json"

# Convert to Q8_0 in a separate venv: the converter needs torch and transformers.
uv venv --python 3.11 third_party/.venv-convert
uv pip install --python third_party/.venv-convert/bin/python \
  -r third_party/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
third_party/.venv-convert/bin/python third_party/llama.cpp/convert_hf_to_gguf.py \
  third_party/models/VulnLLM-R-7B --outtype q8_0 \
  --outfile third_party/models/vulnllm-r-7b-q8_0.gguf
shasum -a 256 third_party/models/vulnllm-r-7b-q8_0.gguf
```

- Model weights, native build outputs, and raw caches are git-ignored
- The conversion is not bit-reproducible across llama.cpp revisions, so the run
  metadata stores the checksum of the file that was served

## Start the server and run

- One slot with the full context (`-np 1`): the default splits the context over
  several slots, and 4 slots of 4096 tokens would cut the answers
- `--reasoning-format none` keeps the `<think>` text in the answer

```bash
> third_party/llama.cpp/build/bin/llama-server \
    -m third_party/models/vulnllm-r-7b-q8_0.gguf \
    -c 16384 -np 1 -ngl 99 --reasoning-format none \
    --host 127.0.0.1 --port 8080
```

- In another terminal, with the venv and `setenv.sh` active:
  ```bash
  > runners/run_vulnllm_r.py --run_id smoke --max_snippets 2
  > runners/run_vulnllm_r.py --run_id r1
  > runners/run_vulnllm_r.py --run_id line_r1 --prompt line
  > score_results.py
  ```
