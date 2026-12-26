# Missing Trading Sessions

## Goal

- Find the trading sessions of an official session calendar that have no closing
  price for one synthetic asset; this is the main task
- Then compute the daily single-session returns of the asset on that calendar,
  without filling the missing prices
- Write the code as a Python script, run it on the visible input, and leave its
  output files in `/app/output/`

## Conventions

- The data describe one synthetic asset, with daily data and dates in the ISO
  format `YYYY-MM-DD`
- Returns are simple returns as fractions, not percents: a rise of the price from
  100 to 101 is a return of `0.01`, not `1`
- A year has 252 trading sessions
  - It is a convention of this task, not a claim about a market; this task needs
    no annualization
- The trading sessions are exactly the dates of `calendar.csv`, a synthetic
  calendar: it skips weekends and some weekday holidays
  - A weekday that is not in `calendar.csv` is a holiday: it is not a session,
    and it is never a missing session
  - Use only `calendar.csv`: its holidays are synthetic, and a holiday of a real
    exchange can be a session here
- A missing session is a session of `calendar.csv` that has no row in
  `prices.csv`
- A single-session return covers one session: from the close of the previous
  session of the calendar to the close of the current one
  - A multi-session return covers a gap of several sessions, e.g., from the
    close before a missing session to the close after it; it is never written
    in a single-session column
- Missing prices are never forward-filled, back-filled, interpolated, or
  estimated in any other way
- An undefined value is written as an empty CSV field, never as `0`, `NaN`, or any
  other text
- Output rows are sorted by date, ascending

## Inputs

- The inputs are in `/app/input/`
- `calendar.csv`: a CSV file with a header row and the column
  - `date`: the date of a trading session, `YYYY-MM-DD`
  - One row per session, sorted by date, ascending, with no duplicate date
- `prices.csv`: a CSV file with a header row and the columns
  - `date`: the date of a trading session, `YYYY-MM-DD`
  - `close`: the closing price of the asset on that session, a positive number,
    never empty
  - At most one row per session, sorted by date, ascending, with no duplicate
    date
  - Every date of `prices.csv` is a session of `calendar.csv`
  - Any session of the calendar can lack a row, and several consecutive sessions
    can lack one
- `params.json`: the parameters of the task
  - This task has no parameter, so the file holds the empty JSON object `{}`

## Output

- Write `missing_sessions.csv`: a CSV file with a header row and exactly the
  column
  - `date`: the date of a missing session
  - Write one row per missing session, sorted by date, ascending, and no other
    row; with no missing session, write only the header row
- Write `returns.csv`: a CSV file with a header row and exactly these columns, in
  this order
  - `date`: the date of the session, as in `calendar.csv`
  - `single_session_return`: the single-session return of the session, as
    defined below
  - Write one row per row of `calendar.csv`, with the same dates, sorted by
    date, ascending, including the missing sessions
- Number the sessions of `calendar.csv` in date order: `t = 0` is the session
  with the earliest date, `t = 1` the next one, and so on; `P_t` is the close of
  the session `t` in `prices.csv`, or missing if the session `t` has no row there
- The previous session of the session `t` is the session `t - 1`: the session of
  `calendar.csv` with the latest date before the date of `t`, whatever weekend or
  holiday lies between them
- The single-session return of the session `t` is:
  ```text
  r_t = P_t / P_{t-1} - 1
  ```
- `r_t` is undefined, and its `single_session_return` field is empty, when:
  - `t = 0`: the first session has no previous session
  - `P_t` is missing: the session `t` is a missing session
  - `P_{t-1}` is missing: the session `t` is the first session after one or
    more missing sessions, and a return from an earlier close would be a
    multi-session return
- Every other session has a return, also when a weekend or a holiday lies
  between it and its previous session
- Compute with 64-bit floats and do not round: write each float with at least 12
  significant digits
- `/app/contract.json` lists the output files, their columns and their types,
  the columns that may be empty, the row rules, and the sort keys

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
  - Create `<OUTPUT_DIR>` if it is missing, and write `missing_sessions.csv` and
    `returns.csv` there, with these exact names
  - Exit with code 0 on success
  - Use no network, and import only the Python standard library, `numpy`,
    `pandas`, and `scikit-learn`
    - The grading environment has only the packages installed in this image: a
      package that you install is not there
  - Finish within 120 seconds per input
    - The grader runs `solve.py` about 11 times, on several inputs, and all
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
- The grader compares each output file with an expected file, row by row in file
  order; the expected values are hidden
  - The header, the column order, and the row count must match exactly
  - A `date` field matches only the same text
  - An empty field matches only an empty expected field, and a non-empty field
    only a non-empty one
  - A non-empty `single_session_return` field must be a finite number `a`, and it
    matches the expected value `e` when:
    ```text
    |a - e| <= atol + rtol * |e|
    ```
  - The tolerance of `single_session_return` is `rtol = 1e-9` and `atol = 1e-12`
  - The tolerance is relative to the expected value `e`, not to your value
- The re-run on the visible input must reproduce the files in `/app/output/` by
  the same rules, with those files in the role of the expected files
- The grader also checks the outputs against the inputs, finding each session by
  its date:
  - The dates of `missing_sessions.csv` are exactly the missing sessions, each
    once, and no holiday
  - No date of either output file is outside `calendar.csv`, and `returns.csv`
    has exactly one row per session
  - Each undefined return of the rules above is an empty field, and every other
    return is a number
- The grader also runs `solve.py` on changed copies of an input, and compares the
  2 outputs by the rules of the re-run:
  - Other closes after a date in `prices.csv`: the output rows up to that date
    must match
  - Only the rows up to a date of both `calendar.csv` and `prices.csv`: the
    output rows up to that date must match
  - Another close on a date: the `single_session_return` of the next session
    must not match
- The task passes only if every check passes
