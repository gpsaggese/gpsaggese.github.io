# Canary candidate bank

This directory contains versioned, deterministic questions used by the Noesis
checker.

The checked-in `v1` bank contains 300 candidates: 50 each from arithmetic,
code tracing, modular arithmetic, list ordering, string transformation, and
table aggregation. Each JSONL record stores:

- a stable ID and bank version
- a task family
- the prompt and known answer
- the deterministic answer normalizer
- the generator seed

These records are **candidates**, not automatically trusted canaries. The live
calibration runtime must run each candidate against the configured healthy and
weak targets. Only candidates that satisfy the calibration policy are persisted
as calibrated and made available to the prober.

Regenerate the bank from the repository root with:

```bash
python3 research/Noesis/scripts/generate_canary_bank.py \
    --output-dir research/Noesis/data/canaries
```

Changing the generator or any answer requires a new bank version after `v1` is
used by a calibration run. Do not silently rewrite a version that has produced
evidence.

## v2 candidates

Keep the seed, candidates, screened bank, journal and database backups
private and outside the repository. The generator requires an explicit
private seed and refuses to overwrite an existing file.
Run from the repository root with the onboarding Python path.

```bash
umask 077
python -m research.Noesis.scripts.generate_canary_bank_v2 --seed "$PRIVATE_SEED" --output-dir "$PRIVATE_CANDIDATES"
python -m research.Noesis.scripts.screen_canary_bank_v2 --bank-dir "$PRIVATE_CANDIDATES" --max-cost-usd 0.55
```

The second command is a dry run. The screen reserves $0.000165 per healthy
call and $0.000021 per weak call. The gateway applies input and output price
ceilings and excludes flat fees. The total is a conservative bound under those
pricing assumptions. The OpenRouter key limit is the external backstop.

For an approved run, keep the SQLite journal outside the repository. Use
`--count 6` for the first two candidates per family. Reuse the same journal
when extending the prefix. A pending attempt requires billing review before
continuing. The adjacent `.passed` file lists screening results only.

Freeze the screened subset in a new directory before calibration. Pass that
directory explicitly with `--bank-dir` and use `--bank-version v2`. Store
the screened subset as `bank.jsonl` with `sha256sum bank.jsonl > SHA256SUMS`.
Set `NOESIS_QOS_BANK_DIR` to the absolute host path of that directory.
Add `-f docker-compose.qos-v2.yml` after the base Compose file to mount it
read-only. Live startup verifies the checksum and all active records.
Calibration needs all four
targets and three attempts each. It must use the same gateway token cap as
live checks. Only one completed run with at least 150 survivors can go live.
