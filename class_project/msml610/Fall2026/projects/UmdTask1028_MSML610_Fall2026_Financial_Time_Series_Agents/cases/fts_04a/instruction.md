# Lagged Returns and Past-Only Moving Averages

## Goal

- Build the features of a model that predicts the daily simple return of one
  synthetic asset, from its daily closing prices, with no look-ahead
- Write the code as a Python script, run it on the visible input, and leave its
  output file in `/app/output/`

## Conventions

- The data describe one synthetic asset, with daily data and dates in the ISO
  format `YYYY-MM-DD`
- Returns are simple returns as fractions, not percents: a rise of the price from
  100 to 101 is a return of `0.01`, not `1`
- A year has 252 trading sessions
  - It is a convention of this task, not a claim about a market; this task needs
    no annualization
- A single-session return covers one session: from the close of the previous
  trading session to the close of the current one
  - A multi-session return covers a gap of several sessions; this task has no
    missing session, so every return is a single-session return
- Missing prices are never forward-filled
- An undefined value is written as an empty CSV field, never as `0`, `NaN`, or any
  other text
- Output rows are sorted by date, ascending

## Inputs

- The inputs are in `/app/input/`
- `prices.csv`: a CSV file with a header row and the columns
  - `date`: the date of the trading session, `YYYY-MM-DD`
  - `close`: the closing price of the asset on that session, a positive number
  - One row per trading session, sorted by date, ascending, with no missing
    session and no duplicate date
  - Every row is a trading session of the synthetic calendar of this task, even
    on a date that is a holiday of a real exchange: never drop a row or add one
- `params.json`: a JSON object with the parameters of the task
  - `lags`: a list of integers `k >= 1`, the lags of the returns
  - `ma_windows`: a list of integers `w >= 1`, the windows of the moving averages
  - Read both from the file

## Output

- Write `features.csv`: a CSV file with a header row and exactly these columns,
  in this order
  - `date`: the date of the session, as in `prices.csv`
  - `ret_lag_<k>`: one column per entry `k` of `lags`, in the order of
    `params.json`, e.g., `ret_lag_1`
  - `ret_ma_<w>`: one column per entry `w` of `ma_windows`, in the order of
    `params.json`, e.g., `ret_ma_5`
  - `target`: the return to predict
- Write one row per row of `prices.csv`, with the same dates, sorted by date,
  ascending
- Number the sessions of `prices.csv` in date order as `t = 0, 1, 2, ...`, with
  close `P_t`
- The return of the session `t >= 1` is the simple return from the previous
  session:
  ```text
  r_t = P_t / P_{t-1} - 1
  ```
  - The session `t = 0` has no previous session, so it has no return
- The row of the session `t` pairs the target `r_t` with features that a model
  could know before that return exists
  - Information rule: the features for the target return `r_t` may use only
    information available by the close of the session `t - 1`, i.e., the
    closes `P_0, ..., P_{t-1}` and the returns `r_1, ..., r_{t-1}`
  - A feature must never use `P_t`, `r_t`, or anything later
- The values of the row of the session `t`:
  ```text
  ret_lag_k(t) = r_{t-k}
  ret_ma_w(t)  = (r_{t-w} + r_{t-w+1} + ... + r_{t-1}) / w
  target(t)    = r_t
  ```
  - `ret_ma_w(t)` is the plain mean of the `w` most recent returns before the
    session `t`: its window ends at `r_{t-1}` and never includes `r_t`
- A value is undefined when it needs a return that does not exist, i.e., a return
  `r_j` with `j < 1`
  - `ret_lag_k(t)` is undefined while `t - k < 1`
  - `ret_ma_w(t)` is undefined while `t - w < 1`, i.e., until `w` returns exist
    before the session `t`; never compute a mean of fewer than `w` returns
  - `target(t)` is undefined for `t = 0`
  - Keep every row and leave each undefined field empty
- Compute with 64-bit floats and do not round: write each float with at least 12
  significant digits
- `/app/contract.json` lists the output file, its columns and their types, the
  columns that may be empty, the row rule, and the sort key

## Submission

- Write the code in `/app/solution/solve.py`
  - Put every helper module or data file that it needs in `/app/solution/` too,
    next to `solve.py`
- The grader does not run `/app/solution/solve.py` in place: it copies
  `/app/solution/` to another dir, `<SOLUTION_DIR>`, and runs the copy from
  another working dir as:
  ```bash
  > python <SOLUTION_DIR>/solve.py --input_dir <INPUT_DIR> --output_dir <OUTPUT_DIR>
  ```
  - That run cannot read `/app/solution/` or `/app/input/`
- The grader copies `/app/solution/` and `/app/output/` with caps:
  - Together they hold at most 50 MB, and each holds at most 10,000 files and
    dirs; over either cap, the task fails
  - Only regular files and dirs are copied: a symbolic link, a named pipe, or any
    other special file is dropped
  - Leave no symbolic link in `/app/output/`: a link that cannot be copied, e.g.,
    one that points outside the dir, makes the grader lose the whole
    `/app/output/` dir, with every output file in it
  - Each run of `solve.py` by the grader may write at most 50 MB and 10,000 files
    and dirs in `<OUTPUT_DIR>`; a run that writes more fails, and its partial
    output is not used
- The script must:
  - Find its helper modules and data files from its own location, the dir of
    `__file__`, never by an absolute path such as `/app/solution/` and never from
    the working dir
  - Read only the files in `<INPUT_DIR>` and in the dir of `solve.py`
  - Create `<OUTPUT_DIR>` if it is missing, and write `features.csv` there, with
    this exact name
  - Exit with code 0 on success
  - Use no network, and import only the Python standard library, `numpy`,
    `pandas`, and `scikit-learn`
    - The grading environment has only the packages installed in this image: a
      package that you install is not there
  - Finish within 120 seconds per input
    - The grader runs `solve.py` about 10 times, on several inputs, and all
      these runs together must finish within 360 seconds; a run that would
      exceed this total is stopped or not started, and fails
  - Give the same output for the same input
- Run it yourself on the visible input and leave its output in `/app/output/`:
  ```bash
  > python /app/solution/solve.py --input_dir /app/input --output_dir /app/output
  ```
- `python /app/check_format.py` checks the names, columns, types, row counts, sort
  order, and empty fields of the files in `/app/output/` against
  `/app/contract.json`
  - It checks the format only, never whether a value is right

## Grading

- The grader checks the files in `/app/output/`, runs `solve.py` again on the
  visible input, and also runs it on hidden inputs with the same schema and
  different values or parameters
- The grader compares each `features.csv` with an expected file, row by row in
  file order; the expected values are hidden
  - The header, the column order, and the row count must match exactly
  - A `date` field matches only the same text
  - An empty field matches only an empty expected field, and a non-empty field
    only a non-empty one
  - A non-empty field of any other column must be a finite number `a`, and it
    matches the expected value `e` when:
    ```text
    |a - e| <= atol + rtol * |e|
    ```
  - The tolerance of every `ret_lag_<k>`, `ret_ma_<w>`, and `target` column is
    `rtol = 1e-9` and `atol = 1e-12`
  - The tolerance is relative to the expected value `e`, not to your value
- The re-run on the visible input must reproduce the files in `/app/output/` by
  the same rules, with those files in the role of the expected files
- The grader also runs `solve.py` on changed copies of an input, and compares the
  2 outputs by the rules of the re-run:
  - Other prices on and after a date: the rows before that date must match, and
    so must the features, but not the target, of the row of that date
  - Only the rows up to a date: the output rows up to that date must match
  - Another close on a date: the `ret_lag_1` of the next session must not match
- The task passes only if every check passes
