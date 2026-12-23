# Racket Sports Puzzle App

- **Goal**: puzzles like chess puzzles for tennis and pickleball: the page shows a
  return of serve, you pick the target, and it says if you are right and why
- **Input**: a fixed list of 40 scenarios in
  [`export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/app/export_puzzles.py),
  and the `P(winner)` model of
  [notebook 01](/research/Optimal_strategy_for_racket_sports/notebooks/racket_sports_01_shot_probability.ipynb)
- **Output**: `puzzles.json`, about 70 KB, which the page reads
- **Users**: players who want to test their shot choice, and the project team for
  demos

## Description of Files

- All the files, alphabetical by path

| File | Description | Cluster |
| :--- | :---------- | :------ |
| [`.gitattributes`](/research/Optimal_strategy_for_racket_sports/app/.gitattributes) | Keeps `index.html` out of Git LFS, unlike the other HTML files of the repo | Page |
| [`export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/app/export_puzzles.py) | Computes the maps of the scenarios and writes `puzzles.json` | Data |
| [`index.html`](/research/Optimal_strategy_for_racket_sports/app/index.html) | The app: one page with its CSS and JavaScript, no build step | Page |
| [`puzzles.json`](/research/Optimal_strategy_for_racket_sports/app/puzzles.json) | The puzzles, one per line; generated, do not edit by hand | Data |

# Description of Executables

- There is 1 executable, and the page

## `export_puzzles.py`

### What It Does

- Computes the `P(winner)` map of each scenario with `compute_winner_heatmap()` of
  notebook 01, and its best region with `find_best_region()`
- Stops if a serve is a fault, or if a best region is too close to the net
- Gives the same file on every run, in about 10 seconds after the container starts

### Examples

- Regenerate `puzzles.json` in the container of the project, from
  `research/Optimal_strategy_for_racket_sports/`:
  ```bash
  > docker_cmd.sh /git_root/research/Optimal_strategy_for_racket_sports/app/export_puzzles.py
  ```

- Write the puzzles to another file, from inside the container:
  ```bash
  > export_puzzles.py --output /tmp/puzzles.json
  ```

## Open the App

- Serve the directory, then open <http://localhost:8000>:
  ```bash
  > cd research/Optimal_strategy_for_racket_sports/app
  > python3 -m http.server
  ```
- Opening `index.html` from disk does not work: browsers do not let such a page
  read `puzzles.json`

# How a Puzzle Works

- You are player 2, at the bottom of the court, with the ball where the serve
  landed; the map is on player 1's half, at the top
  - The page rotates the court by 180 degrees from the figures of the notebooks,
    where player 1 is at the bottom
- **Guess**: pick a target, change it as often as you like, then confirm it; each
  puzzle takes one guess
- **Progress**: a reload or Back keeps the guesses, the sport, and the puzzle
  - They are in the storage of the browser tab: a new tab starts over
  - They are dropped when `puzzles.json` changes
- **Right or wrong**: a guess is right if its cell is in the best region, with the
  rule of the paper, or if its `P(winner)` is at most 0.01 (1 point) below the best
  cell
  - The best cell is the one with the highest `P(winner)`
  - A cell is in the best region if its `P(winner)` is within 2 standard errors of
    the best cell: `p_best - p <= 2 * sqrt(se_best^2 + se^2)`
  - Each standard error is `se = sqrt(p * (1 - p) / n_samples)`, from the same
    5000 samples as `p`
  - The rule of the region is also in `puzzles.json`, as `best_region_rule`; its last
    sentence, that only the region is right, does not cover the 1 point
  - The 1 point is a choice of the page (`MAX_RIGHT_GAP`), not of the paper: the
    outline on the court is still the best region
- **Rank**: 1 is the highest `P(winner)`, and equal cells share a rank
- **Star**: the cell in the middle of the best region, as in the notebooks; it can
  be another cell than the best one
- **Why**: every shot is a winner, lands out, or lands in and is reached by player
  1, so the page names the one that costs the most compared with the best cell

## Format of `puzzles.json`

- Positions are in meters from the center of the net, in the frame of the
  notebooks: player 1 at `y < 0`, player 2 at `y > 0`

| Field | Content |
| :---- | :------ |
| `model` | Samples per cell, seed, and reaction time of player 1 |
| `best_region_rule` | The rule above, in words |
| `sports` | Court lines and grid size of each sport |
| `puzzles[].id`, `sport`, `serve_side` | Name of the puzzle, sport, and "deuce" or "ad" |
| `puzzles[].std_xy` | Spread of the return, sideways and in depth, as standard deviations |
| `puzzles[].ball_speed_mps`, `player1_speed_mps` | Speed of the return, and running speed of player 1 |
| `puzzles[].turns[].hitter` | Who has the ball |
| `puzzles[].turns[].player1_xy`, `player2_xy` | Where the players are |
| `puzzles[].turns[].p_winner`, `p_in` | The maps, rounded to 3 decimals: along `x` first, from the baseline of player 1 to the net |
| `puzzles[].turns[].best_cell`, `best_region`, `region_middle_cell` | Positions in these lists, computed before the rounding |

- `turns` is the hook for the multi-turn puzzles of
  [#1232](https://github.com/gpsaggese/gpsaggese.github.io/issues/1232)
  - Every puzzle has 1 turn in v1.0
  - The page skips a puzzle with more turns, so they can be added to the file
    before the page can play them

# Known Limits

- **No net**: `P(winner)` has no net and no trajectory, so it overrates a shot that
  lands just over the net
  - The scenarios with an aim point of the best region less than 3 m from the net
    are left out, and `export_puzzles.py` checks it (`MIN_NET_DISTANCE_M`)
  - This removes every tennis scenario with a small spread: the smallest one in
    the tennis puzzles is 0.5 m sideways and 1.0 m in depth
  - It also makes the pickleball puzzles with player 1 at the center of the
    baseline look alike: their best region always touches the 3 m limit
- **Player 1 off the center of the baseline**: in half of the puzzles, which is an
  extension beyond the model agreed with GP in
  [#624](https://github.com/gpsaggese/gpsaggese.github.io/issues/624), pending GP
- **No play after the bounce**: player 1 must reach the landing point before the
  ball lands
  - In the 28 puzzles with player 1 at or near the baseline, the best target is
    therefore a short ball, 3 to 6 m past the net, where a real player would aim deep
  - How to model the bounce is pending GP; until then the page shows "Prototype: the
    model ignores the bounce and the net"

## For v1.1

- The net and the trajectory in `P(winner)`, and then the shots close to the net
- Multi-turn puzzles, from #1232
- Badminton and padel; padel needs spin

# Review roadmap

- **Purpose**: review the puzzle app from the model to the page
- Entry points, in run order:
  - [`export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/app/export_puzzles.py):
    writes the puzzles
  - [`index.html`](/research/Optimal_strategy_for_racket_sports/app/index.html):
    plays them
- Layers, bottom first:
  - [`racket_sports_01_shot_probability_utils.py`](/research/Optimal_strategy_for_racket_sports/notebooks/racket_sports_01_shot_probability_utils.py):
    the model; the app has no model of its own
  - [`export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/app/export_puzzles.py):
    the scenarios and the JSON file
- **Cycles in the import graph**: none

## Testing

- Run the tests of the export, from inside the container:
  ```bash
  > pytest research/Optimal_strategy_for_racket_sports/test/test_export_puzzles.py
  ```
- The page has no automated test in the repo: check it by hand in a browser

## Files and Reading Time

- Reading speed, in lines per min: 40 for docs and tests, 20 for code
- The rows are in reading order inside each kind

| Read | File | Kind | Lines | Mins | Changed | Docs | Tests |
| :--- | :--- | :--- | ----: | ---: | :------ | :--- | :---- |
| [ ] | [`export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/app/export_puzzles.py) | code | 383 | 20 | yes | This file | [`test_export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/test/test_export_puzzles.py) |
| [ ] | [`index.html`](/research/Optimal_strategy_for_racket_sports/app/index.html) | code | 722 | 37 | yes | This file | None |
| [ ] | [`README.md`](/research/Optimal_strategy_for_racket_sports/app/README.md) | doc | 176 | 5 | yes | | |
| [ ] | [`test_export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/test/test_export_puzzles.py) | test | 278 | 7 | yes | | |

- **Skipped**: `puzzles.json`, since it is generated
- Running `export_puzzles.py` writes `export_puzzles.py.log` next to it: do not
  commit it
