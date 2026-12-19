"""Score the blind human review against the answer key."""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    labels = pd.read_csv(HERE / "review_labels.csv")
    key = pd.read_csv(HERE / "review_key.csv", keep_default_na=False)
    df = labels.merge(key, on="id", validate="one_to_one")
    assert len(df) == 40 and df["label"].isin(["yes", "no", "unsure"]).all()
    df["flag"] = df["flag"].astype(str).eq("True")
    real = df["kind"] == "real"
    groups = {
        "real_accepted_by_model": real & df["flag"],
        "real_rejected_by_model": real & ~df["flag"],
        "decoy": ~real,
    }
    res = {
        name: {
            k: int((df.loc[mask, "label"] == k).sum())
            for k in ("yes", "no", "unsure")
        }
        for name, mask in groups.items()
    }
    print(json.dumps(res, indent=1))
    (HERE / "review_results.json").write_text(json.dumps(res, indent=1))
    print(df[["id", "symbol", "kind", "flag", "label"]].to_string(index=False))


if __name__ == "__main__":
    main()
