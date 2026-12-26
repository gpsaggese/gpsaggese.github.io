# Historical Risk and Drawdown Metrics

## Goal

- Compute the drawdowns and the historical risk metrics of one asset from its
  daily closing prices: annualized return, volatility, Sharpe ratio, maximum
  drawdown, Value at Risk, and expected shortfall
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
- A single-session return covers one session: from the close of the previous
  trading session to the close of the current one
  - A multi-session return covers a gap of several sessions; this task has no
    missing session, so every return is a single-session return
- Missing prices are never forward-filled; this task has no missing price
- An undefined value is written as an empty CSV field, never as `0`, `NaN`, or any
  other text
  - Every value of `drawdowns.csv` is defined, so none of its fields is empty
  - The one value that can be undefined is `recovery_date` in
    `risk_metrics.json`, written as the JSON `null`
- A loss is a positive number in `var_historical` and `expected_shortfall`
- Output rows are sorted by date, ascending

## Inputs

- The inputs are in `/app/input/`
- `prices.csv`: a CSV file with a header row and the columns
  - `date`: the date of the trading session, `YYYY-MM-DD`
  - `close`: the daily closing price of the asset on that session, adjusted for
    dividends and splits, a positive number
  - One row per trading session, sorted by date, ascending, with no missing
    session, no duplicate date, and no missing value
  - Every row is a trading session of this task, even on a date that is a holiday
    of a real exchange: never drop a row or add one
  - Some close is below an earlier close, so the maximum drawdown is negative
- `params.json`: a JSON object with the parameters of the task
  - `periods_per_year`: the number of sessions in a year, an integer
  - `risk_free_rate`: the annual risk-free rate as a decimal fraction, e.g.,
    `0.02` for 2%
  - `var_alpha`: the tail fraction of the Value at Risk, a number between 0 and
    1, e.g., `0.05` for the 5% worst returns
  - Read all 3 from the file: hidden inputs may have other values
- The inputs make `N * var_alpha` a non-integer, where `N` is defined below

## Method

- Number the rows of `prices.csv` in date order as `t = 0, 1, ..., N`, with close
  `P_t`: `N` is the number of rows minus 1
- The return of the session `t = 1, ..., N` is the simple return from the
  previous session:
  ```text
  r_t = P_t / P_{t-1} - 1
  ```
  - The session `t = 0` has no previous session, so it has no return: there are
    `N` returns
- The wealth index starts at 1, and the drawdown is measured from the running
  high of the wealth up to and including the session `t`:
  ```text
  wealth_t   = P_t / P_0
  drawdown_t = wealth_t / max(wealth_0, ..., wealth_t) - 1
  ```
  - `drawdown_t` is never positive, and it is 0 on a session with a new high
  - The running high never uses a session after `t`
- The return and the risk of the whole period:
  ```text
  n_returns             = N
  annualized_return     = (P_N / P_0) ^ (periods_per_year / N) - 1
  m                     = (r_1 + ... + r_N) / N
  s                     = sqrt( ((r_1 - m)^2 + ... + (r_N - m)^2) / (N - 1) )
  annualized_volatility = sqrt(periods_per_year) * s
  rf                    = risk_free_rate / periods_per_year
  sharpe_ratio          = sqrt(periods_per_year) * (m - rf) / s
  ```
  - `annualized_return` is the geometric rate, not `periods_per_year * m`
  - `s` is the sample standard deviation, with divisor `N - 1`, not `N`; the
    volatility and the Sharpe ratio use the same `s`
  - `rf` is the risk-free rate of one session, and `m - rf` is the average of
    the excess returns `r_t - rf`
- The maximum drawdown and its episode:
  ```text
  max_drawdown      = min(drawdown_0, ..., drawdown_N)
  t_trough          = the smallest t with drawdown_t = max_drawdown
  t_peak            = the largest t <= t_trough with
                      wealth_t = max(wealth_0, ..., wealth_{t_trough})
  t_recovery        = the smallest t > t_trough with wealth_t >= wealth_{t_peak}
  drawdown_duration = t_recovery - t_peak
  ```
  - `trough_date`, `peak_date`, and `recovery_date` are the dates of the rows
    `t_trough`, `t_peak`, and `t_recovery`
  - If no row after `t_trough` has `wealth_t >= wealth_{t_peak}`, the series
    never recovers: `recovery_date` is `null`, and
    `drawdown_duration = N - t_peak`, the rows up to the last one
  - `drawdown_duration` counts rows, i.e., trading sessions, not calendar days
- The historical Value at Risk and expected shortfall of the tail fraction
  `var_alpha`:
  ```text
  r_(1) <= r_(2) <= ... <= r_(N)   the N returns sorted ascending
  k                  = ceil(N * var_alpha), the smallest integer >= N * var_alpha
  var_historical     = -r_(k)
  expected_shortfall = -(r_(1) + r_(2) + ... + r_(k)) / k
  ```
  - `var_historical` is one of the returns, negated: never interpolate between
    2 sorted returns
  - `expected_shortfall` is the average loss of the same `k` smallest returns,
    the return `r_(k)` included
  - Equal returns need no rule: they give the same values
- Compute with 64-bit floats and do not round: write each float with at least 12
  significant digits

## Output

- Write `drawdowns.csv`: a CSV file with a header row and exactly these columns,
  in this order
  - `date`: the date of the session, as in `prices.csv`
  - `wealth`: `wealth_t`
  - `drawdown`: `drawdown_t`
  - One row per row of `prices.csv`, with the same dates, sorted by date,
    ascending, and no empty field
- Write `risk_metrics.json`: one JSON object with exactly these keys
  - `n_returns`, `drawdown_duration`: JSON integers
  - `annualized_return`, `annualized_volatility`, `sharpe_ratio`,
    `max_drawdown`, `var_historical`, `expected_shortfall`: numbers
  - `trough_date`, `peak_date`: strings `YYYY-MM-DD`
  - `recovery_date`: a string `YYYY-MM-DD`, or `null` if the series never
    recovers
- `/app/contract.json` lists the output files, their columns or keys and their
  types, the keys that may be `null`, the row rule, and the sort key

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
  - Create `<OUTPUT_DIR>` if it is missing, and write `drawdowns.csv` and
    `risk_metrics.json` there, with these exact names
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
- The grader compares `drawdowns.csv` with an expected file, row by row in file
  order, and `risk_metrics.json` with an expected object, key by key; the
  expected values are hidden
  - The header, the column order, and the row count of `drawdowns.csv` must
    match exactly, and `risk_metrics.json` must have exactly the keys above
  - A `date`, `trough_date`, or `peak_date` value matches only the same text, and
    `n_returns` or `drawdown_duration` only the same integer
  - `recovery_date` matches only the same text when the expected value is a
    date, and only `null` when it is `null`
  - No expected field of `drawdowns.csv` is empty, so an empty field never
    matches
  - Any other value must be a finite number `a`, and it matches the expected
    value `e` when:
    ```text
    |a - e| <= atol + rtol * |e|
    ```
  - The tolerance of every float column of `drawdowns.csv` and every float key
    of `risk_metrics.json` is `rtol = 1e-9` and `atol = 1e-12`
  - The tolerance is relative to the expected value `e`, not to your value
- The re-run on the visible input must reproduce the files in `/app/output/` by
  the same rules, with those files in the role of the expected files
- The grader also runs `solve.py` on changed copies of a hidden input, which keep
  every property of the inputs above:
  - Only the rows up to a cut date: every row of `drawdowns.csv` up to that date
    must match the run on the full input by the rules of the re-run, so a
    drawdown never depends on a later close
  - Another `risk_free_rate`: `sharpe_ratio` must match the formula above at the
    new rate, with the tolerance of `sharpe_ratio`
- The task passes only if every check passes
