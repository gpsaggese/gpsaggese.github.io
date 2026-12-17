# Phone Demo: Our Models Offline on a Phone

The live demo of the final presentation: the trained models answer math and
logic problems on a phone in airplane mode. No server, cloud or network is
involved; the model file is on the phone and runs on its CPU.

The point it makes: a model small enough to run offline on a phone is the
practical payoff of the project's question, how good small models can get.

**Status.** The phone files are exported, checked and evaluated on a laptop
CPU (below). The test on a real phone in airplane mode (Step 5) is not done
yet, so the demo is not verified on a phone; do Step 5 before presenting.

## How It Works

```
Hugging Face checkpoint  --deploy/gguf_export.py-->  <name>-f16.gguf  --llama-quantize-->  <name>-q4_k_m.gguf
(models/grpo2_<size>/final)                          (16-bit, reference)                    (4-bit, ~1/3 the size)
                                                                                                     |
                                     phone app (PocketPal AI / LLM Farm / ChatterUI)  <-- AirDrop / USB
```

- **GGUF** is the single-file format of `llama.cpp`, the inference engine that
  phone apps embed. The file holds the weights, the tokenizer and the prompt
  template.
- **Quantization** stores weights in 8 or 4 bits instead of 16. The 358M
  model shrinks from ~776 MB (16-bit) to ~413 MB (8-bit, `Q8_0`) or ~280 MB
  (4-bit, `Q4_K_M`) and runs faster, at a small cost in accuracy that we measure before choosing.
- **Prompt template.** Phone apps are chat apps; our models are not chat
  models. They expect `Problem: <question>\nSolution:\n` and write steps,
  then `#### <answer>`, then an end-of-text token. The GGUF file stores a
  template that wraps whatever is typed into that format, so the apps work
  without settings. Text that already starts with `Problem:` or `Premises:`
  is kept as typed (needed for logic problems).
- **Tokenizer.** Our own 32k byte-level BPE (one token per digit, reserved
  logic symbols) is not in llama.cpp's list of known tokenizers. As trained,
  its pre-tokenizer is the same as SmolLM's (llama.cpp: `smollm`); the
  released models on the Hub store it re-saved by `transformers` with Qwen2's
  split rule (llama.cpp: `qwen2`), which gives the same token ids on all our
  eval texts. `gguf_export.py` detects which form it has, declares it, and
  then *checks* that the token ids are identical to the Hugging Face
  tokenizer's; a mismatch stops the run.

## What Was Verified

### Before the Real Run

On a laptop, with llama.cpp `v1.1.0` and small models trained with our code
(`test/test_gguf_export.py` runs the same checks):

| Check | Result |
|---|---|
| Conversion of a Qwen2-style model with our tokenizer (16-bit, Q8_0, Q4_K_M) | works |
| Token ids, GGUF vs. Hugging Face, 316-token tokenizer (407 texts) | 407 / 407 identical |
| Token ids, 2,154-token tokenizer, held-out English templates (807 texts) | 807 / 807 identical |
| Template: typed question -> `Problem: ...\nSolution:\n`; `Premises: ...` kept | correct (in llama.cpp) |
| Greedy solutions, 16-bit GGUF vs. Hugging Face (same weights) | 30 / 30 identical |

### On the Six Released Models

`export_all.sh` on the six GRPO models from
[huggingface.co/ShigaGo9](https://huggingface.co/ShigaGo9), on a MacBook
(Apple silicon, CPU only), llama.cpp `v1.1.0`, `LIMIT=300` (300 GSM8K and 300
ProofWriter depth-5 problems, evenly spaced over each file). Reports:
`results/phone/<name>.json`.

Checks, every size (`check` in each report):
- token ids identical on 907 / 907 texts: 7 probes, 300 GSM8K prompts, the
  same 300 prompts with their gold solutions, and 300 ProofWriter prompts
  (ProofWriter eval records have no gold solution);
- template correct in llama.cpp for a typed question and a typed `Premises:`
  logic problem;
- greedy solutions identical to Hugging Face on 40 / 40 problems: 20 / 20
  GSM8K and 20 / 20 ProofWriter.

| Size | File to ship | Size on disk | GSM8K (16-bit / shipped) | ProofWriter d5 (16-bit / shipped) | Full eval, HF model (GSM8K / PW) |
|---|---|---|---|---|---|
| 1M | `logi-chopper-1M-q4_k_m.gguf` | 6 MB | 2.3 / 2.3 | 59.3 / 57.7 | 2.9 / 57.5 |
| 10M | `logi-nami-10M-q4_k_m.gguf` | 23 MB | 18.7 / 17.3 | 58.7 / 58.7 | 17.3 / 58.0 |
| 50M | `logi-sanji-50M-q4_k_m.gguf` | 58 MB | 29.0 / 29.7 | 61.7 / 59.7 | 27.4 / 62.0 |
| 119M | `logi-robin-119M-q8_0.gguf` | 154 MB | 40.0 / 41.0 | 64.7 / 66.7 | 38.4 / 68.3 |
| 358M | `logi-zoro-358M-q8_0.gguf` | 413 MB | 43.0 / 42.0 | 69.7 / 69.3 | 42.3 / 67.5 |
| 1.31B | `logi-luffy-1.3B-q4_k_m.gguf` | 831 MB | 46.7 / 45.7 | 66.0 / 66.3 | 46.3 / 66.0 |

- The GGUF files score like the original models (last column: the full test
  sets from `results/eval/`, greedy, Hugging Face). With 300 problems a
  difference of 1-3 points is within noise (standard error ≈ 2.8 points at
  40%).
- 119M and 358M ship the 8-bit file because their 4-bit files lost 3.0 and
  2.7 GSM8K points, just over the 2-point rule. This is noise-level: the
  119M 4-bit file also *gained* 3.6 points on ProofWriter, and the 358M one
  tied. The rule is conservative, not evidence that 4-bit hurts these sizes.
- Repeat runs of the same file can differ by about 1 point (`llama-server`
  answers 4 requests in one batch, which is not bit-identical from run to
  run); the picks did not change between our two runs.
- Speed on the laptop CPU (4 parallel requests) ranges from ~1,300 tokens/s
  (1M) to ~50 tokens/s (1.31B, 4-bit); phone speed is measured in step 5.
- Each report comes from one `export_all.sh` run; all six sizes took 1.5
  hours.

## Step 1: Build llama.cpp (Once)

On a laptop or a Zaratan login node. CPU only: no GPU is needed for any step.

```bash
> git clone --depth 1 --branch v1.1.0 https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
> cd ~/llama.cpp
> cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
> cmake --build build -j 8 --target llama-quantize llama-server
> export LLAMA_CPP_DIR=~/llama.cpp
```

- The converter runs in the project's Python environment (it needs `torch`,
  `transformers`, `numpy`; `gguf_export.py` puts llama.cpp's `gguf-py` on the
  path itself).
- If the cluster's compiler is too old for llama.cpp, build on the laptop and
  run the conversion there (copy the checkpoints with `rsync`).

## Step 2: Convert, Check and Evaluate All Sizes

The six models are public, so this runs on any laptop. From the project
directory, download them into the folders `export_all.sh` expects (≈4 GB) and
build the two eval sets from the public datasets:

```bash
> hf download ShigaGo9/logi-zoro-358M --local-dir models/grpo2_q0.5b/final
# ... same for logi-chopper-1M (models/grpo2_q1m_lr2e-5/final), logi-nami-10M
# (grpo2_q10m), logi-sanji-50M (grpo2_q50m), logi-robin-119M (grpo2_q125m),
# logi-luffy-1.3B (grpo2_q1.5b)
> hf download openai/gsm8k main/test-00000-of-00001.parquet --repo-type dataset --local-dir data/raw/gsm8k
> hf download tasksource/proofwriter --repo-type dataset --include "data/test-*" --local-dir data/raw/proofwriter
> python -c "
import json, os, logic_slm_realdata as r, logic_slm_proofwriter as pw
d = 'data/processed/corpus_v2/eval'; os.makedirs(d, exist_ok=True)
for name, recs in [('real_gsm8k-test', r.load_gsm8k_test('data/raw')),
                   ('real_pw-depth5', pw.build_eval('data/raw', per_depth=350, seed=0))]:
    open(f'{d}/{name}.jsonl', 'w').writelines(json.dumps(x, ensure_ascii=False) + '\n' for x in recs)"
```

This gives 1,319 GSM8K and 2,100 ProofWriter depth-5 problems (350 per proof
depth 0-5), the sizes of the sets in `results/eval/`. Then:

```bash
> LLAMA_CPP_DIR=~/llama.cpp ./deploy/phone/export_all.sh          # all six sizes, 358M first
> LLAMA_CPP_DIR=~/llama.cpp ./deploy/phone/export_all.sh q0.5b    # only the 358M model
```

For each size this:

1. converts the GRPO checkpoint (`models/grpo2_<size>/final`, for 1M
   `models/grpo2_q1m_lr2e-5/final`) to `models/gguf/<name>-f16.gguf`;
2. quantizes it to `-q8_0.gguf` and `-q4_k_m.gguf`;
3. checks the 16-bit file:
   - identical token ids on 7 probe strings, every GSM8K prompt, every GSM8K
     prompt + gold solution, and every ProofWriter prompt (ProofWriter eval
     records have no gold solution; a probe covers a logic solution in our
     format);
   - the template, rendered by llama.cpp, for a typed question and a typed
     `Premises:` logic problem;
   - identical greedy solutions on 20 problems from *each* eval set;
   - a token id mismatch or a wrong template stops the script here with an
     error (non-zero exit code), before the evaluation;
4. evaluates the three files on `LIMIT` (default 300) GSM8K and ProofWriter
   depth-5 problems, evenly spaced over each file (greedy, CPU, through
   `llama-server`), and measures tokens/s. All six sizes take about 1.5 hours
   on a laptop, most of it for 1.31B;
5. picks the smallest file whose accuracy on *both* sets is within 2 points of
   16-bit. The rule is conservative, but with 300 problems it is driven by
   noise (standard error ≈ 2.8 points): a 4-bit file can miss it by chance and
   the larger 8-bit file is shipped instead;
6. writes `results/phone/<name>.json` (commit it; the `.gguf` files stay in
   `models/`, which is gitignored).

| Size | Name | Folder |
|---|---|---|
| 1M | `logi-chopper-1M` | `models/grpo2_q1m_lr2e-5/final` |
| 10M | `logi-nami-10M` | `models/grpo2_q10m/final` |
| 50M | `logi-sanji-50M` | `models/grpo2_q50m/final` |
| 119M | `logi-robin-119M` | `models/grpo2_q125m/final` |
| 358M | `logi-zoro-358M` | `models/grpo2_q0.5b/final` |
| 1.31B | `logi-luffy-1.3B` | `models/grpo2_q1.5b/final` |

Single steps, for debugging:

```bash
> python deploy/gguf_export.py convert --model models/grpo2_q0.5b/final --name logi-zoro-358M
> python deploy/gguf_export.py check --model models/grpo2_q0.5b/final \
    --gguf models/gguf/logi-zoro-358M-f16.gguf --eval data/processed/corpus_v2/eval/real_gsm8k-test.jsonl
> python deploy/gguf_export.py eval --gguf models/gguf/logi-zoro-358M-*.gguf \
    --eval data/processed/corpus_v2/eval/real_gsm8k-test.jsonl --limit 100
```

**How to read the report.** A report is written only when the check passed:
`check.tokenizer.identical` equals `check.tokenizer.n` and every
`check.template.cases` entry is `ok` (otherwise `check` and `all` print the
check, with the mismatches, and exit with an error). `check.generation`
gives the identical greedy solutions per eval set; it should be (nearly) all:
16-bit and 32-bit arithmetic can flip a close call, but a systematic
difference means the conversion is wrong. `eval` lists each file's size,
accuracy per set and tokens/s; `pick` is the file to ship.

## Step 3: Copy the File to the Phone

The files are in `models/gguf/`; the one to ship for each size is the
report's `pick` (table above). If they were made on the cluster, fetch them
first:

```bash
> rsync -av <user>@login.zaratan.umd.edu:<project dir>/models/gguf/ ~/phone_models/
```

Then AirDrop (iPhone) or USB / Files (Android) the `.gguf` file to the phone.
The six chosen files together take ~1.5 GB; check free space first.

## Step 4: Load It in the App

Any llama.cpp-based app works. PocketPal AI (iPhone and Android) is the
default; LLM Farm (iPhone) and ChatterUI (Android) are alternatives. App
menus change between versions, so the settings are given by name.

| Setting | Value | Why |
|---|---|---|
| Model | add the `.gguf` file as a local model | the app does not need to download anything |
| Chat template | keep the one from the file (do not pick a preset such as ChatML) | the file's template builds our prompt |
| Stop | the end-of-text token is used automatically; if the app asks, add `<\|endoftext\|>` and `\nProblem:` | the model ends every solution with end-of-text |
| Max new tokens | 512 | long word problems need ~200 tokens |
| Temperature | 0 (or the lowest allowed) | greedy decoding, as in the evaluation |
| System prompt | empty | the models were never trained with one |
| Context length | 2048 | the models' training context |

If an app ignores the file's template and offers only presets, use its raw
completion / "no template" mode and type the full prompt:

```
Problem: A baker makes 12 trays of 24 cookies and sells 150 cookies. How many cookies are left?
Solution:
```

## Step 5: Airplane-Mode Test (10 Problems)

Turn on airplane mode (and turn Wi-Fi off), restart the app, load the model,
and run the 10 problems of `demo_problems.md`. Record:

| # | Problem | Gold | Model answer | Correct | Tokens/s | Time to answer (s) |
|---|---|---|---|---|---|---|
| 1 | | | | | | |

Also record once per model: phone model and RAM, app and version, file
(`q4_k_m` / `q8_0`), file size, memory used while answering (Settings /
battery or developer screen), and load time. Put the table in
`results/phone/phone_test.md`.

## Step 6: The Presentation Demo

See `demo_problems.md` for the exact problems and answers.

1. Phone in airplane mode, screen mirrored to the projector (iPhone: Screen
   Mirroring to a Mac with QuickTime "New Movie Recording" and the phone as
   camera; Android: `scrcpy` over USB).
2. Show the file size (413 MB for the 358M `Q8_0` file) and airplane mode.
3. Three prepared problems on the 358M model: a word problem, a 6-step
   arithmetic expression (shows the step-by-step rewrite format), a
   ProofWriter-style logic question.
4. One problem from the audience.
5. Size sweep: the same 2-step and 6-step problems on the 1M, 10M, 50M and
   358M models. Expected from the evaluation (accuracy at 2 / 6 steps): 1M
   ~38% / 2%, 10M ~80% / 18%, 50M ~93% / 45%, 358M ~98% / 74%; reasoning
   appears between 10M and 50M.
6. Fallback: a screen recording of the same demo made the day before, and the
   laptop running the same `.gguf` file:
   ```bash
   > ~/llama.cpp/build/bin/llama-server -m models/gguf/logi-zoro-358M-q8_0.gguf --port 8080
   # open http://localhost:8080 (llama.cpp's own chat page)
   ```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Converter: `BPE pre-tokenizer was not recognized` | `convert_hf_to_gguf.py` was run directly; use `gguf_export.py`, which declares the pre-tokenizer |
| `unexpected tokenizer` from `gguf_export.py` | the checkpoint's tokenizer is not ours (the check refuses anything llama.cpp would split differently) |
| `check failed ...: token ids differ` | do not ship; the printed check lists the texts and both id sequences |
| The model answers in chat style or repeats the question | the app replaced the template: select the file's template or use raw mode |
| The answer never ends | stop token not set; add `<\|endoftext\|>` as a stop word, max tokens 512 |
| Out of memory on the phone | use the 4-bit file, or a smaller size; 1.31B needs ~1 GB free |
| `llama-server exited with code ...` | the error ends with the last lines of `llama-server`'s log (wrong path, file not GGUF, out of memory) |
| `llama-server did not start in 600 s` | the laptop is short of memory or slow; close other programs, or wait longer with `--server-timeout` (`gguf_export.py`) |

## Licenses

Our weights are trained from scratch and are public on Hugging Face under
CC-BY-4.0 (see each model card; training-data licenses MIT, CC-BY-4.0 and
ODC-By were checked). The GGUF files are the same weights in another format
and carry the same license.
