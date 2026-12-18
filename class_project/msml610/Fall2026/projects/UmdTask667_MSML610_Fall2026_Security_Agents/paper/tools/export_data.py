#!/usr/bin/env python3
"""
Snapshot the results the paper uses into `paper/data/`.

This is the ONLY script that reads outside `paper/`. Run it from anywhere inside
the project dir to refresh the snapshot:
> python3 paper/tools/export_data.py

Everything else in `paper/` (figures, tables, LaTeX) reads `paper/data/` only,
so the `paper/` dir can be copied elsewhere and still builds.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

PAPER = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.dirname(PAPER)
OUT = os.path.join(PAPER, "data")

# Paper label -> (agent, run_id) of `results/normalized/`.
RUNS = {
    "Bandit": ("bandit", "r1"),
    "Semgrep": ("semgrep", "r1"),
    "Cisco quick": ("ai_deep_sast_quick", "quick_r1"),
    "gpt-oss-120b (plain prompt)": ("plain_llm", "r1"),
    "Vulnhuntr": ("vulnhuntr", "r1"),
    "VulnLLM-R": ("vulnllm_r", "r1"),
    "VulnLLM-R +line": ("vulnllm_r", "line_r1"),
    "Qwen3.5-4B (single call)": ("qwen_agent", "e0_m4b_plain"),
    "Qwen3.5-9B (single call)": ("qwen_agent", "e0_m9b_plain"),
    "LangGraph Qwen3.5-4B (CoT+FS)": ("qwen_agent", "m4b_cotfs"),
    "LangGraph Qwen3.5-9B (CoT)": ("qwen_agent", "m9b_cot"),
    "RepoAudit": ("repoaudit", "r1"),
}


EXP0 = f"{ROOT}/results/experiments/exp0_baseline"


def _load(agent, run_id):
    base = f"{ROOT}/results/normalized/{agent}/{run_id}"
    if run_id.startswith("e0_"):  # Exp 0 single-call runs live in experiments/
        base = f"{EXP0}/{run_id}"
    meta = json.load(open(base + ".meta.json"))
    path = base + ".findings.jsonl"
    f = pd.read_json(path, lines=True) if os.path.getsize(path) else pd.DataFrame({"snippet_id": []})
    return meta, f


def main():
    os.makedirs(OUT, exist_ok=True)
    # Exp 0 is not under `results/normalized/`, so score it with the repo scorer
    # in a temp dir and append the rows to the snapshot.
    tmp = tempfile.mkdtemp()
    os.makedirs(f"{tmp}/qwen_agent")
    for r in ["e0_m4b_plain", "e0_m9b_plain"]:
        for ext in ["findings.jsonl", "meta.json"]:
            shutil.copy(f"{EXP0}/{r}.{ext}", f"{tmp}/qwen_agent/{r}.{ext}")
    # The project dir is 5 levels below the root of the course repo (see `setenv.sh`).
    helpers = os.environ.get("HELPERS_ROOT", os.path.join(ROOT, *[".."] * 5, "helpers_root"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, helpers]))
    subprocess.run([sys.executable, f"{ROOT}/score_results.py", "--results_dir", tmp,
                    "--output_file", f"{tmp}/s.csv"], cwd=ROOT, env=env, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sc = pd.concat([pd.read_csv(f"{ROOT}/results/scores.csv"), pd.read_csv(f"{tmp}/s.csv")])
    sc.drop_duplicates(["agent", "run_id"]).to_csv(f"{OUT}/scores.csv", index=False)
    labels = pd.read_csv(f"{ROOT}/benchmark/labels.csv")
    labels["pile"] = np.select(
        [labels.type.eq("seeded"), labels.type.eq("secure"),
         labels.type.eq("cve") & labels.vulnerable, labels.type.eq("cve")],
        ["Seeded", "Secure", "CVE before", "CVE after"], "other")
    flags = labels[["snippet_id", "pile", "vulnerable", "cwe", "owasp_2025"]].set_index("snippet_id")
    runs = []
    for name, (agent, run_id) in RUNS.items():
        meta, f = _load(agent, run_id)
        s = pd.Series(np.nan, index=flags.index)  # NaN = snippet not scored
        s[meta["snippet_ids"]] = 0.0
        s[s.index.isin(f.snippet_id)] = 1.0
        flags[name] = s
        runs.append({"name": name, "agent": agent, "run_id": run_id,
                     "model": meta.get("model", ""), "seconds": meta.get("seconds"),
                     "tokens_in": meta.get("tokens_in"), "tokens_out": meta.get("tokens_out"),
                     "n_findings": meta["n_findings"], "n_scored": meta["n_snippets"],
                     "tool_version": meta.get("tool_version", "")})
    flags.reset_index().to_csv(f"{OUT}/flags.csv", index=False)
    pd.DataFrame(runs).to_csv(f"{OUT}/runs.csv", index=False)
    # Qwen A1/A2 study table, parsed from the committed summary.
    txt = open(f"{ROOT}/results/experiments/study_summary.md").read()
    recs = []
    for model, block in re.findall(r"## (qwen3\.5:\w+)-q4_K_M\n(.*?)(?=\n## |\Z)", txt, flags=re.S):
        for line in block.splitlines():
            if line.startswith("|") and not line.startswith("|---") and "config" not in line:
                cells = [c.strip() for c in line.strip("|").split("|")]
                for variant, c in zip(["base", "+A1", "+A2", "+A1+A2"], cells[1:]):
                    p, r, f1, sr, cwe, fpr = map(float, c.split(" / "))
                    recs.append(dict(model=model, prompt=cells[0], variant=variant, precision=p,
                                     recall=r, f1=f1, strict_recall=sr, cwe_acc=cwe, fpr=fpr))
    pd.DataFrame(recs).to_csv(f"{OUT}/qwen_ablation.csv", index=False)
    print("Wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
