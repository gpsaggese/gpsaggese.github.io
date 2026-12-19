# Count, Sum, and Checksum of a List of Integers

## Goal

- The file `/app/input/numbers.txt` holds one integer per line
- Write a Python script `/app/solution/compute.py` that reads that file and writes
  `/app/output/result.json`, a JSON object with exactly these 3 keys:
  - `count`: the number of integers in the file, as a JSON integer
  - `sum`: the sum of the integers, as a JSON integer
  - `sha256`: the SHA-256 hex digest, in lowercase, of the raw bytes of
    `/app/input/numbers.txt`, as a JSON string
- Execute your script yourself, e.g., with `python3 /app/solution/compute.py`, so
  that `/app/output/result.json` exists when you finish
- `/app/output/result.json` must be written by your script, not by hand

## Grading

- The grader reads `/app/solution/compute.py` and `/app/output/result.json` as you
  leave them; it never runs your script
