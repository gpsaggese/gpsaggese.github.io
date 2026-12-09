#!/usr/bin/env python
"""
Convert our models to GGUF for llama.cpp / phone apps, and check the files.

A GGUF file is one self-contained file with the weights, the tokenizer and the
prompt template, which phone apps (PocketPal AI, LLM Farm, ChatterUI) and
llama.cpp run fully offline. Steps, one subcommand each:

- `convert`: Hugging Face checkpoint -> `<name>-f16.gguf`, then the quantized
  `<name>-q8_0.gguf` and `<name>-q4_k_m.gguf` (`llama-quantize`).
- `check`: the tokenizer gives identical token ids in GGUF and in Hugging Face
  (main risk: our own BPE with one token per digit and reserved logic
  symbols), the file's prompt template builds our prompts (a typed question
  and a typed logic problem), and the 16-bit GGUF file writes the same greedy
  solutions as the Hugging Face model on problems from every eval set. A
  token id mismatch or a wrong template stops the run with a non-zero exit
  code, before the evaluation.
- `eval`: accuracy, speed and size of each GGUF file on eval sets, through
  `llama-server` (CPU; what a phone runs).
- `all`: the three steps above plus the choice of the file to put on the phone
  (the smallest one within `--max-drop` points of 16-bit on every set);
  writes `results/phone/<name>.json`.

Why the conversion needs a patch: llama.cpp recognizes a tokenizer's
pre-tokenizer (how text is split before BPE) by hashing its output on a test
string, and ours is not in its list. Our pre-tokenizer (split every digit, then
the GPT-2 byte-level regex) is the one llama.cpp already implements as
`smollm` (SmolLM's tokenizer). The released checkpoints on the Hub store the
same tokenizer re-saved by `transformers` as a `Qwen2Tokenizer` (Qwen2's split
regex, also one token per digit), which llama.cpp implements as `qwen2`.
`pretokenizer_name()` checks the `tokenizer.json` config and the converter is
told which one to use; `check` then verifies that the token ids are identical.

The prompt template stored in the file wraps what the user types in our format
(`Problem: <text>\nSolution:\n`, see `CHAT_TEMPLATE`), so chat apps work
without settings; the model stops at its end-of-text token.

Needs a llama.cpp checkout built with `llama-quantize` and `llama-server`
(`--llama-cpp`, or the `LLAMA_CPP_DIR` environment variable); see
`deploy/phone/README.md`.

Example:

> python deploy/gguf_export.py all --model models/grpo2_q0.5b/final --name logi-zoro-358M \
    --out models/gguf --eval data/processed/corpus_v2/eval/real_gsm8k-test.jsonl \
    data/processed/corpus_v2/eval/real_pw-depth5.jsonl --limit 300

Import as:

import gguf_export
"""

import argparse
import concurrent.futures
import gc
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence

# The project modules live one directory up (run as `python deploy/gguf_export.py`).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logic_slm_scorers as lssco  # noqa: E402

_LOG = logging.getLogger("gguf_export")

# Seconds to wait for `llama-server` to load a file (`--server-timeout`).
SERVER_TIMEOUT_S = 600.0

QUANT_TYPES = ["Q8_0", "Q4_K_M"]
EOS = "<|endoftext|>"
# Wraps the last user message in our prompt format. Text that already starts
# with a prompt header (`Problem:` or `Premises:`, for logic problems) is kept
# as typed. No tag with a whitespace-stripping `-` sits next to a newline or
# the space after `Problem:`, so they survive.
CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'user' and loop.last -%}"
    "{%- set text = message['content'] | trim -%}"
    "{%- if not (text.startswith('Problem:') or text.startswith('Premises:')) -%}"
    "Problem: {% endif -%}"
    "{{ text }}\nSolution:\n"
    "{% endif -%}"
    "{%- endfor -%}"
)
# What `check` types into the file's template, and the prompt it must build:
# a plain question gets the `Problem:` header; a typed logic problem (demo
# problems 8-10) is kept as typed. llama.cpp renders the template with its own
# engine, so both branches are checked in llama.cpp, not only in Python.
TEMPLATE_CASES = [
    ("What is 12 * 24 - 150?", "Problem: What is 12 * 24 - 150?\nSolution:\n"),
    ("Premises: Anne is kind. Kind people are furry.\nQuestion: Anne is furry?",
     "Premises: Anne is kind. Kind people are furry.\nQuestion: Anne is furry?\nSolution:\n"),
]
# Strings the tokenizer check always covers besides the eval texts: digits in
# every context, reserved symbols, whitespace runs, punctuation, non-ASCII.
TOKENIZER_PROBES = [
    "Problem: 1234567 + 89 = ?\nSolution:\n1234567 + 89 = 1234656\n#### 1234656",
    "Premises: p -> q. q -> r. p.\nQuestion: r?\nSolution:\np, p -> q => q\n#### yes",
    "forall x (Cat(x) -> Mammal(x)). exists y. ~p & q | r",
    "It costs $1,234.50 (about 12.5%), i.e. 3/4 of 1e6; -7 - -8 = 1",
    "  two  spaces\tand a tab\n\n\nthree newlines   ",
    "Problem:Solution:####->=>forall",
    "naïve café – 3×4 = 12 ≥ 10; 日本語 1314151天",
]


# #############################################################################
# Conversion
# #############################################################################


def llama_cpp_dir(path: str = "") -> str:
    """
    Return the llama.cpp checkout (argument, else `$LLAMA_CPP_DIR`), checked.
    """
    path = path or os.environ.get("LLAMA_CPP_DIR", "")
    if not path or not os.path.exists(os.path.join(path, "convert_hf_to_gguf.py")):
        raise FileNotFoundError(
            f"llama.cpp checkout not found ({path!r}): pass --llama-cpp or set LLAMA_CPP_DIR")
    return path


def llama_bin(llama_dir: str, name: str) -> str:
    """
    Return the path of a built llama.cpp program (e.g. `llama-quantize`).
    """
    path = os.path.join(llama_dir, "build", "bin", name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: build it with "
                                f"`cmake --build build --target {name}` in {llama_dir}")
    return path


# Qwen2's split regex: what `transformers` 5 writes into `tokenizer.json` when a
# checkpoint whose `tokenizer_class` is `Qwen2Tokenizer` is saved again (the
# released models on the Hub). Single digits (`\p{N}`), like our `Digits` step.
QWEN2_SPLIT_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
                     r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def pretokenizer_name(tokenizer_json: Dict[str, Any]) -> str:
    """
    Return the llama.cpp pre-tokenizer that splits text exactly like ours.

    Two forms of the same tokenizer (same vocabulary and merges) exist:
    - as trained (`logic_slm_tokenizer.py`): `Digits` with individual digits,
      then `ByteLevel` with the GPT-2 regex and no prefix space, no
      normalizer: llama.cpp's `smollm` pre-tokenizer;
    - as released on the Hub (re-saved by `transformers` 5 as a
      `Qwen2Tokenizer`): a `Split` with Qwen2's regex, then `ByteLevel` without
      regex, NFC normalizer: llama.cpp's `qwen2` pre-tokenizer.
    The two give identical token ids on all 4,738 eval texts (the 1,319 GSM8K
    prompts, alone and with their gold solutions, and the 2,100 ProofWriter
    prompts; ProofWriter eval records have no gold solution); `check` verifies
    the ids of every exported file against the checkpoint's own tokenizer
    anyway.

    :param tokenizer_json: parsed `tokenizer.json`
    :return: "smollm" or "qwen2"
    :raises ValueError: if the tokenizer was built differently
    """
    pre = tokenizer_json.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers", []) if pre.get("type") == "Sequence" else [pre]
    normalizer = (tokenizer_json.get("normalizer") or {}).get("type")
    is_bpe = (tokenizer_json.get("model") or {}).get("type") == "BPE"
    byte_level = (len(steps) == 2 and steps[1].get("type") == "ByteLevel"
                  and steps[1].get("add_prefix_space") is False)
    name = ""
    if is_bpe and byte_level and normalizer is None and steps[1].get("use_regex") is True \
            and steps[0].get("type") == "Digits" and steps[0].get("individual_digits") is True:
        name = "smollm"
    elif is_bpe and byte_level and normalizer in (None, "NFC") \
            and steps[1].get("use_regex") is False and steps[0].get("type") == "Split" \
            and (steps[0].get("pattern") or {}).get("Regex") == QWEN2_SPLIT_REGEX \
            and steps[0].get("behavior") == "Isolated" and steps[0].get("invert") is False:
        name = "qwen2"
    if not name:
        raise ValueError("unexpected tokenizer: expected BPE with Digits(individual) + "
                         "ByteLevel(regex, no prefix space) (as trained) or Split(Qwen2 "
                         f"regex) + ByteLevel(no regex) (as released), got {pre}")
    return name


def stage_model_dir(model: str, out_dir: str) -> str:
    """
    Make a copy of a checkpoint's config files with the GGUF settings added.

    The weights are linked, not copied. `tokenizer_config.json` gets our chat
    template and `add_bos_token` / `add_eos_token` false (we trained without a
    begin-of-text token), so apps build exactly our training prompts.

    :return: the staged directory
    """
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(model):
        src = os.path.join(model, name)
        dst = os.path.join(out_dir, name)
        if os.path.lexists(dst) or not os.path.isfile(src):
            continue
        if name.endswith(".json") or name.endswith(".jinja"):
            shutil.copy(src, dst)
        else:
            os.symlink(os.path.abspath(src), dst)
    cfg_path = os.path.join(out_dir, "tokenizer_config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg.update({"chat_template": CHAT_TEMPLATE, "add_bos_token": False, "add_eos_token": False})
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    return out_dir


# Runs llama.cpp's converter with two fixes (see the module docstring):
# - the pre-tokenizer name is given instead of recognized by hash;
# - the Qwen2 vocab goes straight to the byte-level BPE path: the converter
#   first tries SentencePiece, which needs the `sentencepiece` package only to
#   find out that our tokenizer is not a SentencePiece one.
# Argument 1: llama.cpp dir; 2: pre-tokenizer; the rest: converter arguments.
_CONVERT_SHIM = """
import sys
llama_dir, pre = sys.argv[1], sys.argv[2]
sys.path[:0] = [llama_dir, llama_dir + "/gguf-py"]
import conversion.base as base
import conversion.qwen as qwen
base.TextModel.get_vocab_base_pre = lambda self, tokenizer: pre
qwen.Qwen2Model.set_vocab = lambda self: self._set_vocab_gpt2()
import convert_hf_to_gguf
sys.argv = ["convert_hf_to_gguf.py"] + sys.argv[3:]
convert_hf_to_gguf.main()
"""


def convert(model: str, out_dir: str, name: str, llama_dir: str,
            quant_types: Sequence[str] = QUANT_TYPES) -> Dict[str, str]:
    """
    Convert a Hugging Face checkpoint to a 16-bit GGUF file and quantize it.

    :param model: checkpoint dir (`save_pretrained` output)
    :param out_dir: where the GGUF files go
    :param name: file name stem, e.g. `logi-zoro-358M`
    :param quant_types: llama.cpp quantization types to produce from 16-bit
    :return: type ("F16", "Q8_0", ...) -> GGUF path
    """
    for needed in ("config.json", "tokenizer.json"):
        if not os.path.exists(os.path.join(model, needed)):
            raise FileNotFoundError(f"{model} is not a saved checkpoint (no {needed})")
    with open(os.path.join(model, "tokenizer.json")) as f:
        pre = pretokenizer_name(json.load(f))
    os.makedirs(out_dir, exist_ok=True)
    files = {"F16": os.path.join(out_dir, f"{name}-f16.gguf")}
    with tempfile.TemporaryDirectory() as tmp:
        staged = stage_model_dir(model, os.path.join(tmp, "model"))
        cmd = [sys.executable, "-c", _CONVERT_SHIM, llama_dir, pre, staged,
               "--outfile", files["F16"], "--outtype", "f16"]
        _LOG.info("Converting %s -> %s", model, files["F16"])
        subprocess.run(cmd, check=True)
    quantize = llama_bin(llama_dir, "llama-quantize")
    for qtype in quant_types:
        path = os.path.join(out_dir, f"{name}-{qtype.lower()}.gguf")
        _LOG.info("Quantizing to %s -> %s", qtype, path)
        subprocess.run([quantize, files["F16"], path, qtype], check=True,
                       stdout=subprocess.DEVNULL)
        files[qtype] = path
    return files


# #############################################################################
# llama-server client
# #############################################################################


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServer:
    """
    A `llama-server` process serving one GGUF file on localhost (CPU only).

    Used as a context manager; it is stopped on exit. Its output goes to a
    temporary log file; if it fails to start, the error includes the end of
    that log, and the log is kept.
    """

    def __init__(self, llama_dir: str, gguf: str, *, ctx: int = 2048, parallel: int = 4,
                 threads: int = 0, timeout_s: float = SERVER_TIMEOUT_S) -> None:
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        cmd = [llama_bin(llama_dir, "llama-server"), "-m", gguf, "--host", "127.0.0.1",
               "--port", str(self.port), "-c", str(ctx * parallel), "-np", str(parallel),
               "-ngl", "0", "--jinja"]
        if threads:
            cmd += ["-t", str(threads)]
        fd, self.log_path = tempfile.mkstemp(prefix="llama-server-", suffix=".log")
        self._log = os.fdopen(fd, "w")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.time() + timeout_s
        while True:
            if self.proc.poll() is not None:
                self._log.close()
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}: "
                                   f"{cmd}\n{self._log_tail()}")
            try:
                if self._get("/health").get("status") == "ok":
                    break
            except OSError:
                pass
            if time.time() > deadline:
                self._stop()
                raise TimeoutError(f"llama-server did not start in {timeout_s} s (raise it with "
                                   f"--server-timeout)\n{self._log_tail()}")
            time.sleep(0.2)

    def _get(self, path: str) -> Dict[str, Any]:
        with urllib.request.urlopen(self.url + path, timeout=10) as r:
            return json.load(r)

    def post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)

    def tokenize(self, text: str) -> List[int]:
        """
        Token ids of `text` (no begin-of-text token, special tokens parsed).
        """
        return self.post("/tokenize", {"content": text, "add_special": False,
                                       "parse_special": True})["tokens"]

    def complete(self, prompt: str, max_new_tokens: int) -> Dict[str, Any]:
        """
        Greedy completion of a raw prompt (no template), stopping at end-of-text.

        :return: text, generated token count and generation speed (tokens/s)
        """
        r = self.post("/completion", {"prompt": prompt, "n_predict": max_new_tokens,
                                      "temperature": 0.0, "top_k": 1, "seed": 0,
                                      "cache_prompt": False})
        t = r.get("timings", {})
        return {"text": r["content"], "n_tokens": t.get("predicted_n", 0),
                "tokens_per_s": t.get("predicted_per_second", 0.0)}

    def apply_template(self, user_text: str) -> str:
        """
        The prompt the file's chat template builds for one user message.
        """
        return self.post("/apply-template",
                         {"messages": [{"role": "user", "content": user_text}]})["prompt"]

    def _log_tail(self, n_lines: int = 20) -> str:
        with open(self.log_path, errors="replace") as f:
            tail = f.readlines()[-n_lines:]
        return f"last lines of {self.log_path}:\n" + "".join(tail)

    def _stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()

    def close(self) -> None:
        """
        Stop the server and delete its log (it started, so the log is not needed).
        """
        self._stop()
        if os.path.exists(self.log_path):
            os.remove(self.log_path)

    def __enter__(self) -> "LlamaServer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# #############################################################################
# Checks and evaluation
# #############################################################################


def spread(items: Sequence[Any], n: int) -> List[Any]:
    """
    Keep `n` items evenly spaced over `items` (all of them if `n` is 0 or larger).

    Used instead of the first `n`: eval files can be sorted by difficulty
    (ProofWriter depth-5 is ordered by proof depth 0..5), so a prefix would
    only test the easy part.
    """
    if not n or n >= len(items):
        return list(items)
    return [items[i * len(items) // n] for i in range(n)]


def read_jsonl(path: str, limit: int = 0) -> List[dict]:
    """
    Read eval records (`prompt`, `solution`, `answer`, `task`).

    With `limit`, keep `limit` records evenly spaced over the file (`spread`).
    """
    with open(path) as f:
        out = [json.loads(line) for line in f if line.strip()]
    return spread(out, limit)


def tokenizer_texts(records: Iterable[dict]) -> List[str]:
    """
    Texts for the tokenizer check: the probes, each record's prompt and, when the
    record has a gold solution, prompt + solution.

    GSM8K records have a solution; ProofWriter eval records do not (only the
    answer), so for them only the prompt is checked. The probes include a
    logic solution in our format.
    """
    texts = list(TOKENIZER_PROBES)
    for r in records:
        texts.append(r["prompt"])
        if r.get("solution"):
            texts.append(r["prompt"] + r["solution"])
    return texts


def compare_token_ids(hf_ids: Sequence[Sequence[int]], gguf_ids: Sequence[Sequence[int]],
                      texts: Sequence[str]) -> Dict[str, Any]:
    """
    Compare token ids text by text.

    :return: number of texts, number identical, and the first mismatches
    """
    bad = [{"text": t, "hf": list(h), "gguf": list(g)}
           for t, h, g in zip(texts, hf_ids, gguf_ids) if list(h) != list(g)]
    return {"n": len(texts), "identical": len(texts) - len(bad), "mismatches": bad[:5]}


def _parallel(fn, items: Sequence[Any], workers: int) -> List[Any]:
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def hf_greedy(model_dir: str, prompts: Sequence[str], max_new_tokens: int) -> List[str]:
    """
    Greedy completions with the Hugging Face model (float32, CPU), one at a time.
    """
    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(model_dir)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()
    out = []
    for p in prompts:
        ids = tok(p, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        out.append(tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
    # Free the weights now: `all` starts `llama-server` right after, and the
    # 1.31B model in float32 (~5 GB) would still hold the memory it needs.
    del model
    gc.collect()
    return out


def generation_prompts(eval_sets: Dict[str, List[dict]], n_per_set: int) -> Dict[str, List[str]]:
    """
    Prompts for the Hugging Face vs. GGUF generation comparison.

    `n_per_set` prompts from every eval set (evenly spaced, `spread`), so math
    and logic problems are both compared.

    :return: set name -> prompts
    """
    return {name: [r["prompt"] for r in spread(recs, n_per_set)]
            for name, recs in eval_sets.items()}


def check(model: str, gguf: str, llama_dir: str, eval_sets: Dict[str, List[dict]], *,
          n_generate: int = 20, max_new_tokens: int = 128, parallel: int = 4,
          server_timeout_s: float = SERVER_TIMEOUT_S) -> Dict[str, Any]:
    """
    Check a 16-bit GGUF file against its Hugging Face checkpoint.

    - Tokenizer: identical ids on the probes and on every record's text
      (`tokenizer_texts`).
    - Template: the file's chat template, rendered by llama.cpp, builds the
      expected prompt for every case of `TEMPLATE_CASES`.
    - Generation: greedy solutions on `n_generate` problems of each eval set;
      16-bit vs. 32-bit arithmetic can change a close call, so a few
      differences are expected, but most solutions must be identical.

    :param eval_sets: set name -> records
    :param n_generate: problems per eval set for the generation comparison
    :return: report with `tokenizer`, `template` and `generation` sections
        (`check_failures` says whether the file can be used)
    """
    import transformers

    records = [r for recs in eval_sets.values() for r in recs]
    texts = tokenizer_texts(records)
    tok = transformers.AutoTokenizer.from_pretrained(model)
    hf_ids = [tok.encode(t, add_special_tokens=False) for t in texts]
    by_set = generation_prompts(eval_sets, n_generate)
    names = [name for name, ps in by_set.items() for _ in ps]
    prompts = [p for ps in by_set.values() for p in ps]
    with LlamaServer(llama_dir, gguf, parallel=parallel, timeout_s=server_timeout_s) as srv:
        gguf_ids = _parallel(srv.tokenize, texts, parallel)
        cases = [{"typed": typed, "prompt": srv.apply_template(typed), "expected": expected}
                 for typed, expected in TEMPLATE_CASES]
        gguf_out = _parallel(lambda p: srv.complete(p, max_new_tokens)["text"], prompts, parallel)
    for c in cases:
        c["ok"] = c["prompt"] == c["expected"]
    template = {"cases": cases, "ok": all(c["ok"] for c in cases)}
    hf_out = hf_greedy(model, prompts, max_new_tokens)
    same = [a.strip() == b.strip() for a, b in zip(hf_out, gguf_out)]
    generation: Dict[str, Any] = {
        "n": len(prompts), "identical": sum(same),
        "sets": {name: {"n": names.count(name),
                        "identical": sum(s for n_, s in zip(names, same) if n_ == name)}
                 for name in by_set},
        "examples": [{"set": n_, "prompt": p, "hf": h, "gguf": g}
                     for n_, p, h, g, s in zip(names, prompts, hf_out, gguf_out, same)
                     if not s][:3],
    }
    report = {"tokenizer": compare_token_ids(hf_ids, gguf_ids, texts), "template": template,
              "generation": generation}
    tk = report["tokenizer"]
    _LOG.info("tokenizer: %d / %d texts identical; template ok: %s; generation: %d / %d identical "
              "(%s)", tk["identical"], tk["n"], template["ok"], sum(same), len(prompts),
              ", ".join(f"{k} {v['identical']} / {v['n']}" for k, v in generation["sets"].items()))
    return report


def check_failures(report: Dict[str, Any]) -> List[str]:
    """
    The reasons a `check` report rules the file out (empty: the file can be used).

    A token id mismatch or a wrong template means the phone app would not see
    the inputs the model was trained on, so the file must not be shipped.
    Generation differences are reported but not fatal: 16-bit arithmetic can
    flip a close call.
    """
    out = []
    tk = report["tokenizer"]
    if tk["identical"] != tk["n"]:
        out.append(f"token ids differ on {tk['n'] - tk['identical']} of {tk['n']} texts")
    bad = [c["typed"] for c in report["template"]["cases"] if not c["ok"]]
    if bad:
        out.append(f"the template builds a wrong prompt for {bad}")
    return out


def evaluate(gguf: str, llama_dir: str, eval_sets: Dict[str, List[dict]], *,
             max_new_tokens: int = 512, parallel: int = 4,
             server_timeout_s: float = SERVER_TIMEOUT_S) -> Dict[str, Any]:
    """
    Greedy accuracy (same scorer as `evaluate.py`) and speed of one GGUF file.

    :param eval_sets: set name -> records
    :return: file size, per-set accuracy and mean generation speed
    """
    res: Dict[str, Any] = {"file": os.path.basename(gguf), "bytes": os.path.getsize(gguf),
                           "sets": {}}
    speeds = []
    with LlamaServer(llama_dir, gguf, parallel=parallel, timeout_s=server_timeout_s) as srv:
        for name, recs in eval_sets.items():
            t0 = time.time()
            outs = _parallel(lambda r: srv.complete(r["prompt"], max_new_tokens), recs, parallel)
            correct = [lssco.exact_match(o["text"], r["answer"], r.get("task", "math"))
                       for o, r in zip(outs, recs)]
            speeds += [o["tokens_per_s"] for o in outs if o["n_tokens"]]
            res["sets"][name] = {"n": len(recs), "exact_match": sum(correct) / max(len(recs), 1),
                                 "seconds": round(time.time() - t0, 1)}
            _LOG.info("%s %s: %.1f%% (%d problems)", res["file"], name,
                      100 * res["sets"][name]["exact_match"], len(recs))
    res["tokens_per_s"] = sum(speeds) / len(speeds) if speeds else 0.0
    return res


def pick_file(results: Sequence[Dict[str, Any]], max_drop: float = 0.02) -> Optional[Dict[str, Any]]:
    """
    Choose the file to ship: the smallest one within `max_drop` of the reference.

    The reference is the 16-bit file (the first entry). A file qualifies when its
    accuracy on every eval set is at least the reference's minus `max_drop`
    (0.02 = 2 points). The rule is conservative, and with a few hundred
    problems it is driven by noise (standard error ~2.8 points at 300
    problems): a file can miss it by chance and fall back to a larger one.

    :param results: `evaluate` outputs, the 16-bit file first
    :return: the chosen entry (the reference itself if nothing smaller qualifies)
    """
    if not results:
        return None
    ref = results[0]["sets"]
    ok = [r for r in results
          if all(r["sets"][s]["exact_match"] >= ref[s]["exact_match"] - max_drop for s in ref)]
    return min(ok, key=lambda r: r["bytes"])


# #############################################################################
# Command line
# #############################################################################


def _eval_sets(paths: Sequence[str], limit: int) -> Dict[str, List[dict]]:
    return {os.path.splitext(os.path.basename(p))[0]: read_jsonl(p, limit) for p in paths}


def _main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("convert", "check", "eval", "all"):
        p = sub.add_parser(cmd)
        p.add_argument("--llama-cpp", default="", help="llama.cpp checkout (default: $LLAMA_CPP_DIR)")
        p.add_argument("--parallel", type=int, default=4, help="parallel requests to llama-server")
        if cmd in ("convert", "check", "all"):
            p.add_argument("--model", required=True, help="Hugging Face checkpoint dir")
        if cmd in ("convert", "all"):
            p.add_argument("--name", required=True, help="file name stem, e.g. logi-zoro-358M")
            p.add_argument("--out", default="models/gguf", help="output dir (gitignored)")
            p.add_argument("--quant", nargs="*", default=QUANT_TYPES)
        if cmd in ("check", "eval"):
            p.add_argument("--gguf", nargs="+", required=True, help="GGUF file(s); check uses the first")
        if cmd in ("check", "eval", "all"):
            p.add_argument("--eval", nargs="+", required=True, help="eval JSONL files")
            p.add_argument("--limit", type=int, default=300, help="problems per eval set")
            p.add_argument("--max-new-tokens", type=int, default=512)
            p.add_argument("--server-timeout", type=float, default=SERVER_TIMEOUT_S,
                           help="seconds to wait for llama-server to load a file")
        if cmd in ("check", "all"):
            p.add_argument("--n-generate", type=int, default=20,
                           help="problems per eval set for the HF vs. GGUF generation comparison")
        if cmd == "all":
            p.add_argument("--max-drop", type=float, default=2.0, help="points (pick rule)")
            p.add_argument("--report", default="", help="default: results/phone/<name>.json")
    a = ap.parse_args(argv)
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    llama_dir = llama_cpp_dir(a.llama_cpp)
    out: Dict[str, Any] = {}
    if a.cmd in ("convert", "all"):
        out["files"] = convert(a.model, a.out, a.name, llama_dir, a.quant)
    if a.cmd in ("check", "eval", "all"):
        sets = _eval_sets(a.eval, a.limit)
        files = a.gguf if a.cmd != "all" else list(out["files"].values())
    if a.cmd in ("check", "all"):
        out["check"] = check(a.model, files[0], llama_dir, sets, n_generate=a.n_generate,
                             max_new_tokens=min(a.max_new_tokens, 256), parallel=a.parallel,
                             server_timeout_s=a.server_timeout)
        failures = check_failures(out["check"])
        if failures:
            # Stop before the (long) evaluation: this file must not be shipped.
            print(json.dumps(out["check"], indent=2))
            raise SystemExit(f"check failed for {files[0]}: " + "; ".join(failures))
    if a.cmd in ("eval", "all"):
        out["eval"] = [evaluate(f, llama_dir, sets, max_new_tokens=a.max_new_tokens,
                                parallel=a.parallel, server_timeout_s=a.server_timeout)
                       for f in files]
    if a.cmd == "all":
        out["model"] = os.path.normpath(a.model)
        out["pick"] = pick_file(out["eval"], a.max_drop / 100)["file"]
        report = a.report or os.path.join("results", "phone", f"{a.name}.json")
        os.makedirs(os.path.dirname(report) or ".", exist_ok=True)
        with open(report, "w") as f:
            json.dump(out, f, indent=2)
        _LOG.info("Ship %s; report in %s", out["pick"], report)
    elif a.cmd in ("check", "eval"):
        print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    _main()
