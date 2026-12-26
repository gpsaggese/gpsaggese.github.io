# Exploratory Data Analysis of Daily Prices

## Goal

- Clean the daily closing prices of one asset, which may hold repeated dates, rows
  out of date order, and missing closes, and describe them: the return of every
  date, a summary of the closes and of the returns, and the highest and the lowest
  returns
- Write the code as a Python script, run it on the visible input, and leave its
  output files in `/app/output/`

## Conventions

- The data describe one asset, with daily data and dates in the ISO format
  `YYYY-MM-DD`
- Returns are simple returns as fractions, not percents: a rise of the price from
  100 to 103 is a return of `0.03`, not `3`
- A year has 252 trading sessions
  - It is a convention of this task, not a claim about a market; the number of
    sessions per year to use is the parameter `periods_per_year`
- A single-session return covers one session: from the close of the previous date
  of the cleaned series to the close of the current one
  - A multi-session return covers a gap of several sessions; a date with a missing
    close stays a row of the cleaned series, never skipped, so no return of this
    task is a multi-session return
  - Every date of the file is a trading session of this task, even on a date that
    is a holiday of a real exchange: only the cleaning below drops a row
- Missing prices are never forward-filled, never backward-filled, never
  interpolated, and never replaced by any other value: a missing close stays
  missing
- An undefined value is written as an empty CSV field, never as `0`, `NaN`, or any
  other text
  - A missing `close` in `returns.csv` and an undefined `return` are empty fields
  - Every field of `extreme_returns.csv` is defined, so none is empty
  - Every value of `eda_summary.json` is defined, so none of them is `null`
- Output rows are sorted by date, ascending, except the rows of
  `extreme_returns.csv`, which are sorted as "Output" says

## Inputs

- The inputs are in `/app/input/`
- `prices.csv`: a CSV file with a header row and the columns
  - `date`: the date of the trading session, `YYYY-MM-DD`
  - `close`: the daily closing price of the asset on that session, adjusted for
    dividends and splits, a positive number, or an empty field when the price is
    missing
  - The file holds about 500 data rows, and it may hold rows out of date order,
    repeated dates, and empty closes: the rows of a repeated date may differ in
    `close`, and any of them may have an empty `close`
- `params.json`: a JSON object with the parameters of the task
  - `periods_per_year`: the number of sessions in a year, an integer
  - `n_extremes`: the number `K` of lowest and of highest returns to list, an
    integer
  - Read both from the file: hidden inputs may have other values
- Every input has at least 100 defined returns (defined in "Method") and a
  positive standard deviation `s`, so every statistic below is defined, and `K`
  is smaller than the number of defined returns

## Method

- Clean the rows of `prices.csv` in this order
  1. `n_rows_raw`: the number of data rows of the file, the header not counted
  2. Duplicates: a row is a duplicate if an earlier row of the file, in the order
     of the rows in the file, has the same `date`
     - `n_duplicate_rows` counts the duplicates
     - Keep the first row of each date in the order of the file, with its own
       `close`, even if that `close` is empty and a later row of the date has a
       `close`; drop every other row of the date
  3. Sort the kept rows by `date`, ascending: this is the deduplicated series,
     with `n_dates` rows, numbered `t = 0, 1, ..., n_dates - 1`, with close `P_t`
  4. Missing: `n_missing_close` counts the rows of the deduplicated series with an
     empty `close`; they stay in the series, and they are never filled
- `first_date` and `last_date` are the dates of the first and of the last row of
  the deduplicated series
- The return of the row `t = 1, ..., n_dates - 1` is the simple return from the
  previous row:
  ```text
  r_t = P_t / P_{t-1} - 1
  ```
  - `r_t` is undefined, an empty field, if `P_t` or `P_{t-1}` is missing: a return
    next to a missing close is undefined, and the row after a missing close is not
    measured from an earlier close
  - The row `t = 0` has no previous row, so its return is undefined
  - `n_returns` is the number of defined returns; write `n` for it, and
    `x_1, ..., x_n` for the defined returns in date order: every statistic of the
    returns uses only them
- The closes of the summary use the non-missing closes of the deduplicated series:
  ```text
  close_min  = the smallest non-missing close
  close_max  = the largest non-missing close
  close_mean = (sum of the non-missing closes) / (n_dates - n_missing_close)
  ```
- The moments and the statistics of the returns:
  ```text
  m                      = (x_1 + ... + x_n) / n
  s                      = sqrt( ((x_1 - m)^2 + ... + (x_n - m)^2) / (n - 1) )
  m2                     = ((x_1 - m)^2 + ... + (x_n - m)^2) / n
  m3                     = ((x_1 - m)^3 + ... + (x_n - m)^3) / n
  m4                     = ((x_1 - m)^4 + ... + (x_n - m)^4) / n
  return_mean            = m
  return_std             = s
  annualized_volatility  = sqrt(periods_per_year) * s
  return_skewness        = sqrt(n * (n - 1)) / (n - 2) * m3 / m2^(3/2)
  g2                     = m4 / m2^2 - 3
  return_excess_kurtosis = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6)
  return_min             = the smallest of x_1, ..., x_n
  return_max             = the largest of x_1, ..., x_n
  ```
  - `s` is the sample standard deviation, with divisor `n - 1`, not `n`; the
    volatility uses the same `s`
  - `return_skewness` is the adjusted Fisher-Pearson sample skewness: the factor
    `sqrt(n * (n - 1)) / (n - 2)` is part of it, and `m3 / m2^(3/2)` alone is not
    the value of this task
  - `return_excess_kurtosis` is the adjusted sample excess kurtosis: the `- 3` of
    `g2`, the factor `(n - 1) / ((n - 2) * (n - 3))`, and the `+ 6` are part of
    it, and `g2` alone is not the value of this task
- The extreme returns: the `K` highest and the `K` lowest of the defined returns
  - Highest: the `K` largest returns, with `rank = 1` the largest
  - Lowest: the `K` smallest returns, with `rank = 1` the smallest
  - Equal returns rank the earlier date first, on both sides
- Compute with 64-bit floats and do not round: write each float with at least 12
  significant digits

## Output

- Write `returns.csv`: a CSV file with a header row and exactly these columns, in
  this order
  - `date`: the date of the row of the deduplicated series
  - `close`: `P_t`, empty where the close is missing
  - `return`: `r_t`, empty where the return is undefined, also on the first row
  - One row per row of the deduplicated series, sorted by date, ascending, so a
    missing close keeps its row
- Write `eda_summary.json`: one JSON object with exactly these keys
  - `n_rows_raw`, `n_duplicate_rows`, `n_dates`, `n_missing_close`, `n_returns`:
    JSON integers
  - `first_date`, `last_date`: strings `YYYY-MM-DD`
  - `close_min`, `close_max`, `close_mean`, `return_mean`, `return_std`,
    `annualized_volatility`, `return_skewness`, `return_excess_kurtosis`,
    `return_min`, `return_max`: numbers
- Write `extreme_returns.csv`: a CSV file with a header row and exactly these
  columns, in this order
  - `side`: the text `highest` or `lowest`
  - `rank`: the rank from 1, an integer
  - `date`: the date of the return
  - `return`: the return
  - `2 K` rows, and no empty field: first the `K` rows with `side = highest`,
    in the order of `rank`, then the `K` rows with `side = lowest`, in the order
    of `rank`; the rows are sorted by `side` as text, `highest` before `lowest`,
    then by `rank`, and this file is not sorted by date
- `/app/contract.json` lists the output files, their columns or keys and their
  types, the columns that may be empty, the row rule, and the sort key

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
  - Create `<OUTPUT_DIR>` if it is missing, and write `returns.csv`,
    `eda_summary.json`, and `extreme_returns.csv` there, with these exact names
  - Exit with code 0 on success
  - Use no network, and import only the Python standard library, `numpy`,
    `pandas`, and `scikit-learn`
    - The grading environment has only the packages installed in this image: a
      package that you install is not there
  - Finish within 120 seconds per input
    - The grader runs `solve.py` about 6 times, on several inputs, and all
      these runs together must finish within 360 seconds; a run that would
      exceed this total is stopped or not started, and fails
  - Give the same output for the same input
- Run it yourself on the visible input and leave its output in `/app/output/`:
  ```bash
  > python /app/solution/solve.py --input_dir /app/input --output_dir /app/output
  ```
- `python /app/check_format.py` checks the names, columns, keys, types, row
  counts, sort order, empty fields, and `null` values of the files in
  `/app/output/` against `/app/contract.json`
  - It checks the format only, never whether a value is right

## Grading

- The grader checks the files in `/app/output/`, runs `solve.py` again on the
  visible input, and also runs it on hidden inputs with the same schema and
  different values or parameters
- The grader compares `returns.csv` and `extreme_returns.csv` with expected files,
  row by row in file order, and `eda_summary.json` with an expected object, key by
  key; the expected values are hidden
  - The header, the column order, and the row count of each CSV file must match
    exactly, and `eda_summary.json` must have exactly the keys above
  - A `date`, `first_date`, `last_date`, or `side` value matches only the same
    text, and a `rank` or a count only the same integer
  - An empty field matches only an empty field: an empty expected `close` or
    `return` never matches a number, and a number never matches an empty field
  - Any other value must be a finite number `a`, and it matches the expected
    value `e` when:
    ```text
    |a - e| <= atol + rtol * |e|
    ```
  - The tolerance of every float column of the CSV files and every float key of
    `eda_summary.json` is `rtol = 1e-9` and `atol = 1e-12`
  - The tolerance is relative to the expected value `e`, not to your value
- The re-run on the visible input must reproduce the files in `/app/output/` by
  the same rules, with those files in the role of the expected files
- The grader also runs `solve.py` on changed copies of a hidden input, which keep
  every property of the inputs above:
  - Only the rows up to a cut date: every row of `returns.csv` up to that date
    must match the run on the full input by the rules of the re-run, so a close or
    a return never depends on a later row
  - One more empty close: with the `close` of one date emptied, the row of that
    date must have an empty `close` and an empty `return`, the next row must have
    an empty `return`, and every other row of `returns.csv` must match the run on
    the unchanged input
- The task passes only if every check passes
