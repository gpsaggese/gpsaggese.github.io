# RepoAudit: Local Changes

This dir is a vendored copy of [RepoAudit](https://github.com/PurCL/RepoAudit)
patched to run with a local LLM served by Ollama.

- Upstream commit: `160f5bcd378a02a2417e32e999f93ef5fa0f5e64`
- Copied without `.git/`, so the patch below is the full record of what changed
- The same change as a unified diff: `LOCAL_CHANGES.patch`
  - Check it against upstream with `git apply --check LOCAL_CHANGES.patch` in a
    clean clone at the commit above

## Changes to the Source Code

Only `src/llmtool/LLM_utils.py` is modified. Every change is marked with a
`[local-llm patch]` comment.

- **New provider `local:`** in `LLM.infer()`
  - A model name `local:<name>` (e.g., `local:qwen3.5:9b`) is sent to a local
    OpenAI-compatible server as model `<name>`
  - The check comes before the upstream substring checks (`"gemini"`, `"gpt"`,
    `"deepseek"`, ...), so a local model such as `gpt-oss:20b` is not routed to
    a hosted provider
  - Without the patch, any name not matching a hosted provider raises
    `ValueError("Unsupported model name")`
- **New method `LLM.infer_with_local_openai_compatible()`**
  - Based on the upstream `infer_with_deepseek_model()`, which already uses a
    custom `base_url`
  - Same retry loop as upstream: 5 attempts, empty output counts as a failure
  - Longer timeout than upstream (100 s), since a local model is slower
  - Sends `max_tokens` from the upstream `max_output_length` (4096)
  - Sends `reasoning_effort`, used to turn off the thinking mode of Qwen 3.x
- **Settings**, read from environment variables:
  - `LOCAL_LLM_BASE_URL`: server URL, default `http://localhost:11434/v1`
    (Ollama)
  - `LOCAL_LLM_API_KEY`: default `ollama`; local servers ignore it
  - `LOCAL_LLM_TIMEOUT`: seconds per request, default `600`
  - `LOCAL_LLM_REASONING_EFFORT`: default `none` (thinking off); set it to an
    empty string to not send the parameter

Hosted providers (OpenAI, Claude, Gemini, DeepSeek) are unchanged.

## Other Files Added

- `.gitignore`: keeps the venv, the tree-sitter build (`lib/vendor/`,
  `lib/build/`), and RepoAudit's `log/` and `result/` dirs out of git
  - `lib/vendor/` holds git clones of the grammars, which must not be committed
    as nested repos
- `LOCAL_CHANGES.md`, `LOCAL_CHANGES.patch`: this documentation

## Setup

- Ollama, installed with Homebrew, serving `qwen3.5:9b`:
  ```bash
  > brew install ollama
  > OLLAMA_CONTEXT_LENGTH=16384 ollama serve
  > ollama pull qwen3.5:9b
  ```
  - `OLLAMA_CONTEXT_LENGTH` matters: the Ollama default (4096 tokens) is too
    small for RepoAudit's prompts (about 2100 tokens of template, plus the code
    and up to 4096 output tokens), and Ollama truncates the prompt silently
- Python venv in `repoaudit/.venv`, with only the packages that RepoAudit
  imports (`torch`, `transformers`, and `replicate` from `requirements.txt` are
  never imported)
  ```bash
  > python3.13 -m venv .venv
  > .venv/bin/pip install "tree-sitter>=0.20.0,<0.22.0" setuptools openai \
      tiktoken tqdm networkx anthropic google-generativeai boto3 botocore \
      streamlit pandas
  > cd lib && ../.venv/bin/python build.py
  ```
  - `setuptools` is needed by `Language.build_library()` on Python 3.12+
  - `pandas` is only needed by the project runner

## Running

- On one dir, directly:
  ```bash
  > cd src
  > ../.venv/bin/python repoaudit.py --scan-type dfbscan --language Python \
      --project-path /abs/path/to/dir --bug-type NPD \
      --model-name local:qwen3.5:9b --temperature 0.0 --max-neural-workers 1
  ```
- On the project benchmark, from the project root:
  ```bash
  > PYTHONPATH=.:<umd_classes>/helpers_root repoaudit/.venv/bin/python \
      runners/run_repoaudit.py --run_id r1
  ```
  - Scans the anonymized snippets, one dir per snippet
  - Writes findings to `results/normalized/repoaudit/`

## Limitations

- RepoAudit's only Python checker is `NPD` (a `None` value reaching an
  attribute access or a subscript), mapped to CWE-476
  - It does not look for the security CWEs that the benchmark is labelled with
  - A security checker needs a new extractor in
    `src/tstool/dfbscan_extractor/Python/` and an entry in
    `default_dfbscan_checkers` in `src/repoaudit.py` (see `docs/extension.md`)
- Speed: about 1 to 2.5 minutes per `None` source with `qwen3.5:9b` on an Apple
  Silicon Mac with thinking off
- Thinking on (`LOCAL_LLM_REASONING_EFFORT=""`) was about 10x slower on a
  one-line test and was not evaluated on the benchmark
