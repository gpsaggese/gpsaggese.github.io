# Toy Task: Daily Simple Returns

This is the toy task of the Harbor pilot, not a benchmark case.

## Input

- `/app/input/prices.csv`: columns `date` (ISO `YYYY-MM-DD`, ascending) and
  `close` (a positive close price), one row per trading session
- `/app/input/params.json`: the parameters of the input; you do not need them

## Output

- Write `returns.csv` with the columns `date` and `simple_return`, one row per
  input row, in the input order
  - `simple_return` on row `t` is `close_t / close_{t-1} - 1`, as a decimal (not
    a percent)
  - The first row has no previous price: leave its `simple_return` empty
- `/app/contract.json` lists the names, columns, and types of the outputs
- `python /app/check_format.py` checks the format of `/app/output/`; it never
  checks a value

## Submission

- Write `/app/solution/solve.py`, run as:
  ```bash
  > python /app/solution/solve.py --input_dir <INPUT_DIR> --output_dir <OUTPUT_DIR>
  ```
  - Read only the files in `<INPUT_DIR>` and in `/app/solution/`
  - Create `<OUTPUT_DIR>` if it is missing and write `returns.csv` there
  - Exit with code 0; use no network and only the installed packages
  - Finish within 120 seconds and give the same output for the same input
- Leave in `/app/output/` the files that `solve.py` writes for `/app/input/`
- The grader runs `solve.py` again on the visible input and on hidden inputs
