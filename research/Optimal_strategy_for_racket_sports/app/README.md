# Racket Sports Puzzle App

- **Goal**: puzzles like chess puzzles for tennis and pickleball: the page shows a
  return of serve, you pick the target, and it says if you are right and why
- **Input**: a fixed list of 33 scenarios, 20 for tennis and 13 for pickleball, in
  [`export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/app/export_puzzles.py),
  and the `P(winner)` maps of
  [notebook 01](/research/Optimal_strategy_for_racket_sports/notebooks/racket_sports_01_shot_probability.ipynb),
  with the model `pong_second_bounce` of
  [`racket_config.yaml`](/research/Optimal_strategy_for_racket_sports/racket_config.yaml)
- **Output**: `puzzles.json`, about 60 KB, which the page reads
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
- Sorts the puzzles of each sport from easy to hard, and computes their difficulty
- Stops if a serve is a fault, if player 1 is not on the baseline, or if a best
  region is too close to the net
- Always uses the model `pong_second_bounce`: the default model of the project and
  `RACKET_MODEL` do not change the puzzles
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

- You are player 2, at the bottom of the court; the map is on player 1's half, at
  the top
  - The page rotates the court by 180 degrees from the figures of the notebooks,
    where player 1 is at the bottom
- **Where you hit the return**: behind your baseline, where the line of the serve
  goes after its bounce: 12.9 m from the net in tennis and 7.6 m in pickleball
  - After a wide serve, this point is past the sideline: if it does not fit, the page
    moves the court to the other side, and keeps the size of the court
- **When you win the point**: the return lands in, and player 1 cannot reach it
  before its second bounce
  - Player 1 waits on the baseline, at its center or 1.5 m to a side, and runs at
    1.5, 3, or 4.5 m/s after a reaction time of 0.2 s
  - Player 1 can meet the ball anywhere on its path, up to 0.79 s after it lands in
    tennis and 0.66 s in pickleball; the ball keeps 60% of its speed after the bounce
- **Order**: from easy to hard in each sport, by what the wrong side of the court
  costs; the page shows the difficulty above the settings
  - The gap is the highest `P(winner)` minus the highest one on the other side of the
    center line
  - Easy is a gap of at least 0.40, medium at least 0.15, and hard less than that;
    the 2 limits are our choice

    | Sport | Easy | Medium | Hard | Deuce | Ad |
    | :---- | ---: | -----: | ---: | ----: | -: |
    | Tennis | 7 | 5 | 8 | 10 | 10 |
    | Pickleball | 7 | 4 | 2 | 6 | 7 |
- **Guess**: pick a target, change it as often as you like, then confirm it; each
  puzzle takes one guess
- **Progress**: a reload or Back keeps the guesses, the sport, and the puzzle
  - They are in the storage of the browser tab: a new tab starts over
  - They are dropped when `puzzles.json` changes
- **Right, close, or wrong**:
  - **Right**: the cell is in the best region, with the rule of the paper, or its
    `P(winner)` is at most 0.01 (1 point) below the best cell
  - **Close**: not right, and at most 0.05 (5 points) below the best cell
  - **Wrong**: the rest
  - For close and wrong the page says how far, e.g., "Close: 3 points below the best"
    and "Wrong: 5.8 points below the best"
  - The page compares the values rounded to 3 decimals, as in `puzzles.json`
  - The best cell is the one with the highest `P(winner)`
  - A cell is in the best region if its `P(winner)` is within 2 standard errors of
    the best cell: `p_best - p <= 2 * sqrt(se_best^2 + se^2)`
  - Each standard error is `se = sqrt(p * (1 - p) / n_samples)`, from the same
    5000 samples as `p`
  - The rule of the region is also in `puzzles.json`, as `best_region_rule`; its last
    sentence, that only the region is right, does not cover the 1 point
  - The 1 point and the 5 points are choices of the page (`MAX_RIGHT_GAP` and
    `MAX_CLOSE_GAP`), not of the paper: the outline on the court is still the best
    region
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
| `model.name` | Model of `racket_config.yaml` |
| `model.n_samples`, `seed`, `reaction_time_s` | Samples per cell, seed, and reaction time of player 1 |
| `model.bounce` | For each sport, `t_b_s`: how long after the landing player 1 can still play the ball, in seconds; and `bounce_speed_ratio`: speed of the ball after the bounce over the one before |
| `best_region_rule`, `difficulty_rule` | The rules above, in words |
| `sports` | Court lines and grid size of each sport |
| `puzzles[].id`, `sport`, `serve_side` | Name of the puzzle, sport, and "deuce" or "ad" |
| `puzzles[].difficulty` | "easy", "medium", or "hard" |
| `puzzles[].serve_xy` | Where the serve landed |
| `puzzles[].std_xy` | Spread of the return, sideways and in depth, as standard deviations |
| `puzzles[].ball_speed_mps`, `player1_speed_mps` | Speed of the return, and running speed of player 1 |
| `puzzles[].turns[].hitter` | Who has the ball |
| `puzzles[].turns[].player1_xy` | Where player 1 waits |
| `puzzles[].turns[].player2_xy` | Where player 2 hits the return: not `serve_xy`, but behind the baseline |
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
  - A rough check of the best targets, with gravity and air drag, and a ball with no
    spin hit at a height of 1.0 m: all 13 pickleball shots clear the net; in tennis
    `tennis_03`, `tennis_09`, `tennis_13`, and `tennis_15` hit it, and `tennis_04` and
    `tennis_19` are borderline
    - At 1.4 m, `tennis_03`, `tennis_13`, and `tennis_15` still hit it, and
      `tennis_09` is borderline
    - Topspin could still make these shots possible
- **No spin**: the ball has no spin and no drag, so the time between its 2 bounces is
  the same for every return
  - This time, and the speed that the ball keeps after the bounce, are assumptions in
    `racket_config.yaml`
- **The second bounce is our choice, only for the app**: the default model of the
  project ends the point at the first bounce. GP can change it
- **In pickleball the best side is almost always away from player 1**: so the depth
  is the real question
  - It is so in all 12 puzzles with player 1 off the center of the baseline, and in
    all 166 such settings that could be a puzzle
  - In tennis it is so in 13 of 14 puzzles
- **Short best targets**: the best cell is 3 to 6 m from the net in 11 of the 20
  tennis puzzles and in all 13 pickleball ones, also with the second bounce
- **Fewer puzzles in pickleball**: 13, since any other setting that could be a
  puzzle, with a best `P(winner)` of at least 0.40, is too similar to one of them
  - Too similar: at most 1 setting differs, and the best cells are the same or
    neighbors, or at least half of the right cells are the same
  - The mirror image of a setting counts as the same, and so do 2 points where
    player 2 hits at most 1 m apart, or 1.5 m in tennis
  - In tennis 2 pairs are this similar: `tennis_01` and `tennis_05`, and `tennis_04`
    and `tennis_09`
- **Player 1 off the center of the baseline**: in 26 of the 33 puzzles, which is an
  extension beyond the model agreed with GP in
  [#624](https://github.com/gpsaggese/gpsaggese.github.io/issues/624), pending GP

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
| [ ] | [`export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/app/export_puzzles.py) | code | 526 | 26 | yes | This file | [`test_export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/test/test_export_puzzles.py) |
| [ ] | [`index.html`](/research/Optimal_strategy_for_racket_sports/app/index.html) | code | 818 | 41 | yes | This file | None |
| [ ] | [`README.md`](/research/Optimal_strategy_for_racket_sports/app/README.md) | doc | 232 | 6 | yes | | |
| [ ] | [`test_export_puzzles.py`](/research/Optimal_strategy_for_racket_sports/test/test_export_puzzles.py) | test | 516 | 13 | yes | | |

- **Skipped**: `puzzles.json`, since it is generated
- Running `export_puzzles.py` writes `export_puzzles.py.log` next to it: do not
  commit it
