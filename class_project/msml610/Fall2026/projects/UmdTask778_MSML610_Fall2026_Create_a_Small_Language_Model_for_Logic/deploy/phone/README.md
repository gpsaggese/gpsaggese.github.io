# Phone Demo: Our Models Offline on a Phone

The live demo of the final presentation: the trained models answer math and
logic problems on a phone in airplane mode. No server, cloud or network is
involved; the model file is on the phone and runs on its CPU.

The point it makes: a model small enough to run offline on a phone is the
practical payoff of the project's question, how good small models can get.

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
  model shrinks from ~775 MB (16-bit) to ~250 MB (4-bit, `Q4_K_M`) and runs
  faster, at a small cost in accuracy that we measure before choosing.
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
  tokenizer's.

## What Was Verified Before the Real Run

On a laptop, with llama.cpp `v1.1.0` and small models trained with our code
(`test/test_gguf_export.py` runs the same checks):

| Check | Result |
|---|---|
| Conversion of a Qwen2-style model with our tokenizer (16-bit, Q8_0, Q4_K_M) | works |
| Token ids, GGUF vs. Hugging Face, 316-token tokenizer (407 texts) | 407 / 407 identical |
| Token ids, 2,154-token tokenizer, held-out English templates (807 texts) | 807 / 807 identical |
| Template: typed question -> `Problem: ...\nSolution:\n`; `Premises: ...` kept | correct (in llama.cpp) |
| Greedy solutions, 16-bit GGUF vs. Hugging Face (same weights) | 30 / 30 identical |

The real 32k tokenizer and the trained models must still pass the same checks:
`export_all.sh` runs them for every size and records them in the report.

## Step 1: Build llama.cpp (Once)

On a Zaratan login node or a laptop. CPU only: no GPU is needed for any step.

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

From the project directory, on a CPU node (e.g. an interactive job on a CPU
partition with ~16 cores):

```bash
> LLAMA_CPP_DIR=~/llama.cpp ./deploy/phone/export_all.sh          # all six sizes, 358M first
> LLAMA_CPP_DIR=~/llama.cpp ./deploy/phone/export_all.sh q0.5b    # only the 358M model
```

For each size this:

1. converts the GRPO checkpoint (`models/grpo2_<size>/final`, for 1M
   `models/grpo2_q1m_lr2e-5/final`) to `models/gguf/<name>-f16.gguf`;
2. quantizes it to `-q8_0.gguf` and `-q4_k_m.gguf`;
3. checks the 16-bit file: identical token ids on the probes plus the prompt
   and gold solution of every eval problem, the template, and identical
   greedy solutions on 20 problems;
4. evaluates the three files on 500 GSM8K and 500 ProofWriter depth-5 problems
   (greedy, CPU, through `llama-server`) and measures tokens/s;
5. picks the smallest file whose accuracy on *both* sets is within 2 points of
   16-bit;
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

**How to read the report.** `check.tokenizer.identical` must equal
`check.tokenizer.n`; any mismatch is listed with both id sequences.
`check.generation.identical` should be (nearly) all: 16-bit and 32-bit
arithmetic can flip a close call, but a systematic difference means the
conversion is wrong. `eval` lists each file's size, accuracy per set and
tokens/s; `pick` is the file to ship.

## Step 3: Copy the File to the Phone

```bash
# Laptop: fetch the chosen files from the cluster.
> rsync -av <user>@login.zaratan.umd.edu:<project dir>/models/gguf/*-q4_k_m.gguf ~/phone_models/
```

Then AirDrop (iPhone) or USB / Files (Android) the `.gguf` file to the phone.
All six 4-bit files together take ~1.2 GB; check free space first.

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
2. Show the file size (~250 MB for 358M) and airplane mode.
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
   > ~/llama.cpp/build/bin/llama-server -m models/gguf/logi-zoro-358M-q4_k_m.gguf --port 8080
   # open http://localhost:8080 (llama.cpp's own chat page)
   ```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Converter: `BPE pre-tokenizer was not recognized` | `convert_hf_to_gguf.py` was run directly; use `gguf_export.py`, which declares the pre-tokenizer |
| `unexpected tokenizer` from `gguf_export.py` | the checkpoint's tokenizer is not ours (the check refuses anything llama.cpp would split differently) |
| Token id mismatches in the report | do not ship; the mismatch list shows the text and both id sequences |
| The model answers in chat style or repeats the question | the app replaced the template: select the file's template or use raw mode |
| The answer never ends | stop token not set; add `<\|endoftext\|>` as a stop word, max tokens 512 |
| Out of memory on the phone | use the 4-bit file, or a smaller size; 1.31B needs ~1 GB free |

## Licenses

Our weights are trained from scratch. A private demo on our own phone is fine.
Before sharing a GGUF file publicly, the same conditions as the Hugging Face
release apply (training-data licenses MIT, CC-BY-4.0 and ODC-By were checked;
course permission is pending).
