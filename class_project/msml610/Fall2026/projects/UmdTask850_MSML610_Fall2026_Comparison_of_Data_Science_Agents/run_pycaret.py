"""
Run PyCaret on one (task, error kind, seed) and print the run record as JSON.

PyCaret pins old versions of pandas and scipy, so it runs in its own virtual
environment (`/opt/venv_pycaret`) and is called from the main environment by
`run_pycaret()` in the utils module:

> /opt/venv_pycaret/bin/python run_pycaret.py --task heart --error_kind clean --seed 42 --run_dir results/runs/heart/clean/pycaret
"""

import argparse
import contextlib
import io
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils as dsautils  # noqa: E402


def _feature_importance(model, columns) -> pd.Series:
    """
    Return the model's own feature importance, if it exposes one.
    """
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        # Linear models: mean absolute coefficient per feature.
        values = np.abs(np.atleast_2d(np.asarray(model.coef_, dtype=float))).mean(axis=0)
    else:
        return pd.Series(dtype=float)
    if len(values) != len(columns):
        # Some models (e.g. with internal transforms) don't map 1:1 to columns.
        return pd.Series(dtype=float)
    return pd.Series(values, index=columns).sort_values(ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--error_kind", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--budget_minutes", type=float, default=2.0)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    os.makedirs(args.run_dir, exist_ok=True)
    inputs = dsautils.make_run_inputs(args.task, args.error_kind, seed=args.seed)
    spec = inputs.spec
    if spec.problem_type == "binary":
        import pycaret.classification as pyc

        sort_by = "AUC"
        # Ridge and linear SVM give no probabilities, so no ROC AUC.
        exclude = ["ridge", "svm"]
    else:
        import pycaret.regression as pyc

        sort_by = "RMSE"
        exclude = None
    log = io.StringIO()
    with dsautils.Timer() as t, contextlib.redirect_stdout(log):
        pyc.setup(
            inputs.train,
            target=spec.target,
            session_id=args.seed,
            verbose=False,
            html=False,
        )
        # 5-fold CV and a time budget, to match AutoGluon's time limit.
        best = pyc.compare_models(
            sort=sort_by,
            fold=5,
            budget_time=args.budget_minutes,
            exclude=exclude,
            verbose=False,
        )
        leaderboard = pyc.pull()
        if spec.problem_type == "binary":
            out = pyc.predict_model(best, data=inputs.test_X, raw_score=True, verbose=False)
            y_pred = out["prediction_label"]
            # Fall back to the 0/1 labels if the model gives no probabilities.
            y_score = out.get("prediction_score_1", y_pred)
        else:
            out = pyc.predict_model(best, data=inputs.test_X, verbose=False)
            y_pred, y_score = out["prediction_label"], None
    metrics = dsautils.evaluate(spec, inputs.y_test, y_pred, y_score)
    # Explainability: model ranking and feature importance.
    leaderboard.to_csv(os.path.join(args.run_dir, "leaderboard.csv"), index=False)
    columns = pyc.get_config("X_train_transformed").columns
    importance = _feature_importance(best, columns)
    importance.to_csv(os.path.join(args.run_dir, "feature_importance.csv"))
    with open(os.path.join(args.run_dir, "pycaret.log"), "w") as f:
        f.write(log.getvalue())
    top = ", ".join(importance.index[:5].astype(str)) if len(importance) else "n/a"
    notes = f"best_model={type(best).__name__}; top_features={top}"
    if spec.problem_type == "binary" and y_score is y_pred:
        notes += "; no probabilities, AUC computed from labels"
    record = dsautils.make_record(inputs, "pycaret", metrics, runtime_s=t.seconds, notes=notes)
    # Last line of stdout: the record, read by run_pycaret() in the utils.
    print(json.dumps(record, default=str))


if __name__ == "__main__":
    main()
