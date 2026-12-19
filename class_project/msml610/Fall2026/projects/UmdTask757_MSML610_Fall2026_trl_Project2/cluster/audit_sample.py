import json
import os
import random
import sys

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
SEED = 42
N = 20


def contradicted_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            for s in r["sentences"]:
                if s["label"] == "contradicted":
                    rows.append((r["question_id"], s))
    return rows


def audit_sample(model, results_dir=f"{OUT}/final_v4", n=N, seed=SEED):
    rows = contradicted_rows(os.path.join(results_dir, f"nli_{model}.jsonl"))
    random.seed(seed)
    return len(rows), random.sample(rows, min(n, len(rows)))


def main(argv):
    if len(argv) not in (2, 3):
        sys.exit("usage: audit_sample.py MODEL [RESULTS_DIR]")
    model = argv[1]
    results_dir = argv[2] if len(argv) == 3 else f"{OUT}/final_v4"
    total, sample = audit_sample(model, results_dir)
    print("model", model, "contradicted sentences", total, flush=True)
    for i, (qid, s) in enumerate(sample, start=1):
        print(i, qid, s["types"], s["contra"], s["sentence"], flush=True)


if __name__ == "__main__":
    main(sys.argv)
