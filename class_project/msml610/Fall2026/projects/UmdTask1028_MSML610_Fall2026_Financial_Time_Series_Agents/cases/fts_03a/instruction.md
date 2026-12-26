# Annualized Rolling Volatility

## Goal

- Compute the annualized rolling volatility of one synthetic asset from its daily
  closing prices
- Write the code as a Python script, run it on the visible input, and leave its
  output file in `/app/output/`

## Conventions

- The data describe one synthetic asset, with daily data and dates in the ISO
  format `YYYY-MM-DD`
- Returns are simple returns as fractions, not percents: a rise of the price from
  100 to 101 is a return of `0.01`, not `1`
- A year has 252 trading sessions
  - It is a convention of this task, not a claim about a market; the number of
    sessions per year to use is the parameter `periods_per_year`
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
  - `window`: the number `w` of returns in each window, an integer of at least 2
  - `periods_per_year`: the number of sessions in a year, an integer
  - Read both from the file: hidden inputs may have other values

## Output

- Write `volatility.csv`: a CSV file with a header row and exactly these columns,
  in this order
  - `date`: the date of the session, as in `prices.csv`
  - `rolling_vol`: the annualized rolling volatility of the session, as defined
    below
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
- The window of the session `t` holds the `w` most recent returns up to and
  including the session `t`: `r_{t-w+1}, ..., r_t`
  - The window is trailing: it never uses a return after the session `t`
  - The window counts returns, not prices: `w` returns span `w + 1` prices
- The volatility of the session `t` is the sample standard deviation of its
  window, with divisor `w - 1`, annualized by the square root of
  `periods_per_year`:
  ```text
  m_t   = (r_{t-w+1} + ... + r_t) / w
  s_t   = sqrt( ((r_{t-w+1} - m_t)^2 + ... + (r_t - m_t)^2) / (w - 1) )
  vol_t = sqrt(periods_per_year) * s_t
  ```
- The sessions `t = 0, ..., w - 1` have fewer than `w` returns, so their
  volatility is undefined
  - Keep their rows and leave their `rolling_vol` fields empty; never compute a
    value from a partial window
  - The first row with a value is the session `t = w`, the first one whose window
    holds `w` returns
- Every session from `t = w` on has a value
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
  - Create `<OUTPUT_DIR>` if it is missing, and write `volatility.csv` there, with
    this exact name
  - Exit with code 0 on success
  - Use no network, and import only the Python standard library, `numpy`,
    `pandas`, and `scikit-learn`
    - The grading environment has only the packages installed in this image: a
      package that you install is not there
  - Finish within 120 seconds per input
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
- The grader compares each `volatility.csv` with an expected file, row by row in
  file order; the expected values are hidden
  - The header, the column order, and the row count must match exactly
  - A `date` field matches only the same text
  - An empty `rolling_vol` field matches only an empty expected field, and a
    non-empty field only a non-empty one
  - A non-empty `rolling_vol` field must be a finite number `a`, and it matches
    the expected value `e` when:
    ```text
    |a - e| <= atol + rtol * |e|
    ```
  - The tolerance of `rolling_vol` is `rtol = 1e-9` and `atol = 1e-12`; it is
    relative to the expected value `e`, not to your value
- The re-run on the visible input must reproduce the files in `/app/output/` by
  the same rules, with those files in the role of the expected files
- The task passes only if every check passes
