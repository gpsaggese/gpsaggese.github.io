# Unsorted Observations and Cumulative Returns

## Goal

- Compute the daily simple return and the cumulative return of one synthetic
  asset from its daily closing prices, whose rows can be in any order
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
    missing session, so every simple return is a single-session return
- Missing prices are never forward-filled
- An undefined value is written as an empty CSV field, never as `0`, `NaN`, or any
  other text
- Output rows are sorted by date, ascending

## Inputs

- The inputs are in `/app/input/`
- `prices.csv`: a CSV file with a header row and the columns
  - `date`: the date of the trading session, `YYYY-MM-DD`
  - `close`: the closing price of the asset on that session, a positive number
  - One row per trading session, with no missing session and no duplicate date
  - The rows are in any order
  - Every row is a trading session of the synthetic calendar of this task, even
    on a date that is a holiday of a real exchange: never drop a row or add one
- `params.json`: the parameters of the task
  - This task has no parameter, so the file holds the empty JSON object `{}`

## Output

- Write `returns.csv`: a CSV file with a header row and exactly these columns, in
  this order
  - `date`: the date of the session, as in `prices.csv`
  - `simple_return`: the simple return of the session, as defined below
  - `cumulative_return`: the cumulative return of the session, as defined below
- Write one row per row of `prices.csv`, with the same dates, sorted by date,
  ascending
- Number the sessions in date order: `t = 0` is the session with the earliest
  date, `t = 1` the next one, and so on; `P_t` is the close of the session `t`
- The previous session of the session `t` is the session `t - 1`: the session
  with the latest date before the date of `t`
- The simple return and the cumulative return of the session `t` are:
  ```text
  r_t = P_t / P_{t-1} - 1
  R_t = (1 + r_1) * (1 + r_2) * ... * (1 + r_t) - 1 = P_t / P_0 - 1
  ```
- The session `t = 0` has no previous session:
  - Its simple return is undefined: keep its row and leave its `simple_return`
    field empty
  - Its cumulative return is `R_0 = 0`: write `0` in its `cumulative_return`
    field
- Every other session has a simple return and a cumulative return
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
  - Create `<OUTPUT_DIR>` if it is missing, and write `returns.csv` there, with
    this exact name
  - Exit with code 0 on success
  - Use no network, and import only the Python standard library, `numpy`,
    `pandas`, and `scikit-learn`
    - The grading environment has only the packages installed in this image: a
      package that you install is not there
  - Finish within 120 seconds per input
    - The grader runs `solve.py` about a dozen times, on several inputs, and all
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
- The grader compares each `returns.csv` with an expected file, row by row in
  file order; the expected values are hidden
  - The header, the column order, and the row count must match exactly
  - A `date` field matches only the same text
  - An empty field matches only an empty expected field, and a non-empty field
    only a non-empty one
  - A non-empty `simple_return` or `cumulative_return` field must be a finite
    number `a`, and it matches the expected value `e` when:
    ```text
    |a - e| <= atol + rtol * |e|
    ```
  - The tolerance of `simple_return` is `rtol = 1e-9` and `atol = 1e-12`
  - The tolerance of `cumulative_return` is `rtol = 1e-9` and `atol = 1e-12`
  - The tolerance is relative to the expected value `e`, not to your value
- The re-run on the visible input must reproduce the files in `/app/output/` by
  the same rules, with those files in the role of the expected files
- The grader also checks the values of each `returns.csv` against the formulas,
  with the rule above and the tolerance of `cumulative_return`; it finds each
  session by its date, and `R_t`, `R_{t-1}`, and `r_t` are the values of your
  file:
  - The session `t = 0` has an empty `simple_return`, and its
    `cumulative_return` `a` matches `e = 0`
  - For each session `t >= 1`, its growth factor `a = 1 + R_t` matches
    `e = (1 + R_{t-1}) * (1 + r_t)`, with `R_{t-1} = 0` for `t = 1`
- The grader also runs `solve.py` on changed copies of an input, and compares the
  2 outputs by the rules of the re-run:
  - The same rows in another order: the whole output must match
  - Other prices after a date, or only the rows up to a date: the output rows up
    to that date must match
  - Another close on a date: the `simple_return` of the next session must not
    match
- The task passes only if every check passes
