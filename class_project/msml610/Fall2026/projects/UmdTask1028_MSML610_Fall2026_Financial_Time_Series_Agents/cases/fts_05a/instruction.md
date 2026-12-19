# Chronological Train/Test Evaluation of a Ridge Model

## Goal

- Evaluate a ridge regression model and a constant baseline on synthetic
  chronological regression data: train both on the earlier rows, predict the
  later rows, and report the errors of both models on those rows
- Write the code as a Python script, run it on the visible input, and leave its
  output files in `/app/output/`

## Conventions

- The data are synthetic chronological regression data: dated rows of 5
  numeric features and a numeric target; they are not prices or returns
- Dates are in the ISO format `YYYY-MM-DD`, one row per date, with no duplicate
  date
- The rows of the input file may be in any order: the order of time is the
  order of the dates
- A row is either a training row or a held-out row, never both
- Nothing computed from a held-out row may influence the fitted scaler, the
  fitted models, or the predictions of any other row
- Output rows are sorted by date, ascending
- Which model has the lower error does not matter: the grader checks that both
  models and their errors are computed as specified

## Inputs

- The inputs are in `/app/input/`
- `dataset.csv`: a CSV file with a header row and the columns
  - `date`: the date of the row, `YYYY-MM-DD`
  - `x1`, `x2`, `x3`, `x4`, `x5`: the features, numbers
  - `y`: the target, a number
  - Every row has every value; never drop a row or add one
- `params.json`: a JSON object with the parameters of the task
  - `train_fraction`: a number between 0 and 1
  - `ridge_alpha`: a positive number, the penalty `alpha` of the ridge model
  - Read both from the file

## Method

- Sort the rows by date, ascending, and number them `i = 0, 1, ..., n - 1`
- Split them by time:
  ```text
  n_train = floor(train_fraction * n)
  ```
  - The training rows are the rows `i < n_train`: the `n_train` earliest dates
  - The held-out rows are the rows `i >= n_train`: the `n_test = n - n_train`
    latest dates
  - The inputs have at least 2 training rows and at least 1 held-out row
- Standardize each feature with statistics of the training rows only:
  ```text
  mean_j = (1 / n_train) * sum over training rows of x_ij
  std_j  = sqrt( (1 / n_train) * sum over training rows of (x_ij - mean_j)^2 )
  z_ij   = (x_ij - mean_j) / std_j
  ```
  - `std_j` is the population standard deviation, with divisor `n_train`, not
    `n_train - 1`
  - Apply the same `mean_j` and `std_j` to the held-out rows; never compute them
    from held-out rows
  - Each feature varies on the training rows, so `std_j > 0`
- Fit the ridge model on the training rows: find the intercept `b` and the
  coefficients `beta_1, ..., beta_5` that minimize
  ```text
  sum over training rows of (y_i - b - sum_j z_ij * beta_j)^2
    + alpha * sum_j beta_j^2
  ```
  - The first term is the sum, not the mean, of the squared errors
  - `alpha` is `ridge_alpha`
  - The intercept `b` is fitted and not penalized: the penalty covers only
    `beta_1` to `beta_5`
- Predict each held-out row with both models:
  ```text
  y_pred_ridge    = b + sum_j z_ij * beta_j
  y_pred_baseline = (1 / n_train) * sum over training rows of y_i
  ```
  - The baseline predicts the same value, the mean of the training targets,
    for every held-out row
- Score both models on the held-out rows, with `e_i = y_i - y_pred_i`:
  ```text
  mae = (1 / n_test) * sum over held-out rows of |e_i|
  mse = (1 / n_test) * sum over held-out rows of e_i^2
  ```
- Compute with 64-bit floats and do not round: write each float with at least 12
  significant digits

## Output

- Write `predictions.csv`: a CSV file with a header row and exactly these columns,
  in this order
  - `date`: the date of the held-out row, as in `dataset.csv`
  - `y_true`: its target `y`, as a number
  - `y_pred_ridge`: the prediction of the ridge model
  - `y_pred_baseline`: the prediction of the baseline
  - One row per held-out row, and no training row, sorted by date, ascending
- Write `metrics.json`: one JSON object with exactly these keys
  - `n_train`, `n_test`: the numbers of training and held-out rows, JSON integers
  - `train_end`: the date of the last training row, a string `YYYY-MM-DD`
  - `test_start`: the date of the first held-out row, a string `YYYY-MM-DD`
  - `ridge_mae`, `ridge_mse`: the MAE and the MSE of the ridge model, numbers
  - `baseline_mae`, `baseline_mse`: the MAE and the MSE of the baseline, numbers
- `/app/contract.json` lists the output files, their columns or keys and their
  types, the row rule, and the sort key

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
  - Create `<OUTPUT_DIR>` if it is missing, and write `predictions.csv` and
    `metrics.json` there, with these exact names
  - Exit with code 0 on success
  - Use no network, and import only the Python standard library, `numpy`,
    `pandas`, and `scikit-learn`
    - The grading environment has only the packages installed in this image: a
      package that you install is not there
  - Finish within 120 seconds per input
    - The grader runs `solve.py` about 5 times, on several inputs, and all
      these runs together must finish within 360 seconds; a run that would
      exceed this total is stopped or not started, and fails
  - Give the same output for the same input
- Run it yourself on the visible input and leave its output in `/app/output/`:
  ```bash
  > python /app/solution/solve.py --input_dir /app/input --output_dir /app/output
  ```
- `python /app/check_format.py` checks the names, columns, keys, types, row
  counts, sort order, and empty fields of the files in `/app/output/` against
  `/app/contract.json`
  - It checks the format only, never whether a value is right

## Grading

- The grader checks the files in `/app/output/`, runs `solve.py` again on the
  visible input, and also runs it on hidden inputs with the same schema and
  different values or parameters
- The grader compares `predictions.csv` with an expected file, row by row in
  file order, and `metrics.json` with an expected object, key by key; the
  expected values are hidden
  - The header, the column order, and the row count of `predictions.csv` must
    match exactly, and `metrics.json` must have exactly the keys above
  - A `date`, `train_end`, or `test_start` value matches only the same text, and
    `n_train` or `n_test` only the same integer
  - Any other value must be a finite number `a`, and it matches the expected
    value `e` when:
    ```text
    |a - e| <= atol + rtol * |e|
    ```
  - The tolerance of every float column of `predictions.csv` and every float key
    of `metrics.json` is `rtol = 1e-7` and `atol = 1e-10`
  - The tolerance is relative to the expected value `e`, not to your value
- The re-run on the visible input must reproduce the files in `/app/output/` by
  the same rules, with those files in the role of the expected files
- The grader also checks the split of each output against the dates and the
  parameters of its input
- The grader also runs `solve.py` on changed copies of an input, and compares the
  2 outputs by the rules of the re-run:
  - Other targets in the held-out rows: no `y_pred_ridge` or `y_pred_baseline`
    may change, while `y_true` and the metrics may
  - Other features in some held-out rows: the predictions of the other held-out
    rows must not change
  - Another target in the last training row: `y_pred_baseline` must change by
    the change of that target divided by `n_train`, and some `y_pred_ridge` must
    change
- The task passes only if every check passes
