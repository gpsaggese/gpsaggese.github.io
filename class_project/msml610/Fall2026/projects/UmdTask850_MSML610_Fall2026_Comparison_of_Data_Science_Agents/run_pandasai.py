"""
Run PandasAI on one (task, error kind, seed) and print the run record as JSON.

PandasAI pins old versions of scipy and pillow, so it runs in its own virtual
environment (`/opt/venv_pandasai`) and is called from the main environment by
`run_pandasai()` in the utils module:

> /opt/venv_pandasai/bin/python run_pandasai.py --task heart --error_kind clean --seed 42 --run_dir results/runs/heart/clean/pandasai

PandasAI answers one natural-language question at a time with generated code,
so the task is asked as two questions in one conversation:
1. a data quality report (saved as `report.md`)
2. predictions for the test table (saved as `predictions.csv`)
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils as dsautils  # noqa: E402


def build_questions(inputs: dsautils.RunInputs) -> Dict[str, str]:
    """
    Phrase the shared task as PandasAI questions over the `train` and `test`
    tables.
    """
    spec = inputs.spec
    if spec.problem_type == "binary":
        output = "columns `row_id`, `prediction` (0 or 1) and `probability` (probability of class 1)"
    else:
        output = "columns `row_id` and `prediction` (predicted value)"
    context = (
        f"Task: {spec.description}\n"
        f"The table `train` holds the training data with the target column "
        f"`{spec.target}`. The table `test` holds the test features without "
        f"labels; `row_id` is an identifier, not a feature.\n"
    )
    report = (
        context
        + "Check the training data for quality problems: missing values, duplicate rows, "
        "columns suspiciously related to the target, and rows that appear in both "
        "`train` and `test`. Return a string report listing each issue you found, "
        "with counts, and how it should be handled."
    )
    predict = (
        context
        + f"Clean the data, handling the issues you found, then train and validate a "
        f"model with {dsautils.ALLOWED_LIBRARIES}. Predict every row of `test` and "
        f"return a DataFrame with {output}, one row per test row."
    )
    return {"report": report, "predict": predict}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--error_kind", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()
    record = run(args.task, args.error_kind, args.seed, args.run_dir)
    # Last line of stdout: the record, read by the utils.
    print(json.dumps(record, default=str))


def run(task: str, error_kind: str, seed: int, run_dir: str, llm=None) -> Dict[str, Any]:
    """
    Run PandasAI end to end and return the run record.

    :param llm: PandasAI LLM; built from the configured provider if None
    """
    import litellm
    import pandasai as pai

    os.makedirs(run_dir, exist_ok=True)
    inputs = dsautils.make_run_inputs(task, error_kind, seed=seed)
    usage = {"prompt": 0, "completion": 0}

    def _track_usage(kwargs, response, start_time, end_time):
        u = getattr(response, "usage", None)
        if u is not None:
            usage["prompt"] += getattr(u, "prompt_tokens", 0) or 0
            usage["completion"] += getattr(u, "completion_tokens", 0) or 0

    litellm.success_callback = [_track_usage]
    pool = None
    if llm is None:
        from pandasai_litellm.litellm import LiteLLM

        config = dsautils.get_llm_config()
        pool = dsautils.make_key_pool(run_dir)
        # Rate limits are handled by `_ask()`, which switches keys.
        llm = LiteLLM(model=config["litellm_model"], api_key=pool.current)

    def _ask(method, question: str):
        """
        Ask PandasAI a question, switching keys on rate-limit errors.
        """
        rate_limits = 0
        while True:
            try:
                answer = method(question)
                if pool is not None:
                    pool.on_success()
                return answer
            except Exception as e:  # pylint: disable=broad-except
                if pool is None or not dsautils.is_rate_limit_error(e):
                    raise
                if rate_limits >= dsautils.MAX_RATE_LIMIT_EVENTS:
                    raise
                rate_limits += 1
                # Raises when every key is out of daily quota.
                wait_s = pool.on_rate_limit(e)
                llm.params["api_key"] = pool.current
                time.sleep(wait_s)

    pai.config.set({"llm": llm, "save_logs": False})
    train = pai.DataFrame(inputs.train, _table_name="train")
    test_X = inputs.test_X.copy()
    test_X.insert(0, "row_id", range(len(test_X)))
    test = pai.DataFrame(test_X, _table_name="test")
    agent = pai.Agent([train, test])
    questions = build_questions(inputs)
    notes = []
    code = {}
    with dsautils.Timer() as t:
        # 1. Data quality report.
        try:
            answer = _ask(agent.chat, questions["report"])
            code["report"] = getattr(answer, "last_code_executed", "") or ""
            with open(os.path.join(run_dir, "report.md"), "w") as f:
                f.write(str(answer.value if hasattr(answer, "value") else answer))
        except Exception as e:  # pylint: disable=broad-except
            if dsautils.is_rate_limit_error(e):
                # Out of free quota: fail, so the grid retries this run later.
                raise
            notes.append(f"report error: {type(e).__name__}: {e}"[:200])
        # 2. Predictions, as a follow-up in the same conversation.
        try:
            answer = _ask(agent.follow_up, questions["predict"])
            code["predict"] = getattr(answer, "last_code_executed", "") or ""
            value = answer.value if hasattr(answer, "value") else answer
            if hasattr(value, "to_csv"):
                value.to_csv(os.path.join(run_dir, "predictions.csv"), index=False)
            else:
                notes.append(f"prediction answer is {type(value).__name__}, not a table")
        except Exception as e:  # pylint: disable=broad-except
            if dsautils.is_rate_limit_error(e):
                # Out of free quota: fail, so the grid retries this run later.
                raise
            notes.append(f"predict error: {type(e).__name__}: {e}"[:200])
    # Save the generated code for the reproducibility score.
    os.makedirs(os.path.join(run_dir, "code"), exist_ok=True)
    for name, text in code.items():
        with open(os.path.join(run_dir, "code", f"{name}.py"), "w") as f:
            f.write(text)
    record = dsautils.finish_llm_run(
        inputs,
        "pandasai",
        run_dir,
        runtime_s=t.seconds,
        prompt_tokens=usage["prompt"],
        completion_tokens=usage["completion"],
        notes="; ".join(notes),
    )
    record["n_code_steps"] = len(code)
    record["key_switches"] = pool.switches if pool is not None else 0
    return record


if __name__ == "__main__":
    main()
