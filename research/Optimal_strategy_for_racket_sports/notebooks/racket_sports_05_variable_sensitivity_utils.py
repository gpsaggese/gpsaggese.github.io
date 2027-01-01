"""
Utilities for the `racket_sports_05_variable_sensitivity` notebook.

The notebook asks which settings of the Milestone 2 model matter for the
probability of a winner (#694, #789). Every run calls the Milestone 2 functions
of `racket_sports_01_shot_probability_utils`, with no copied math:
`compute_winner_heatmap()`, `find_best_region()`, and `find_best_target()`.

- Part 1: one setting at a time, around the defaults and a fast player 1; what the
  middle of the half loses, also as the error of the return grows
- Part 2: the corners of the settings and the best serve for player 1
- Part 3: the speed ratio check and the reaction time comparison
- Part 4: which variables matter

Import as:

import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_05_variable_sensitivity_utils as rosfrsnrs0vsu
"""

import dataclasses
import itertools
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebo
import helpers.hprint as hprint
import matplotlib.colors as mcolors
import matplotlib.patheffects as mpatheff
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from tqdm.autonotebook import tqdm

import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_01_shot_probability_utils as rosfrsnrs0spu
from research.Optimal_strategy_for_racket_sports import (
    racket_config,
    racket_params,
    racket_strategy_utils,
)

_LOG = logging.getLogger(__name__)

# The parameters of `racket_config.yaml`.
_CONFIG = racket_config.get_racket_config()


def init_loggers(notebook_log: logging.Logger) -> None:
    """
    Wire the notebook logger into the utils logger.

    :param notebook_log: logger owned by the notebook
    """
    _LOG.debug(hprint.to_str("notebook_log"))
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)


# #############################################################################
# Settings
# #############################################################################

_SPORTS = {
    sport.name: sport
    for sport in (racket_params.TENNIS, racket_params.PICKLEBALL)
}

# Slider ranges of Cell 2.1 of the `racket_sports_01_shot_probability` notebook:
# the corners are the slider ends.
BALL_SPEED_MIN_MPS = _CONFIG.notebook_01.ball_speed_min_mps
V_P_MIN_MPS = _CONFIG.notebook_01.v_p_min_mps
V_P_MAX_MPS = _CONFIG.notebook_01.v_p_max_mps
# Two values are tied if they are within this many standard errors of their
# difference, as for the best region.
_TIE_N_SE = _CONFIG.map_defaults.best_region_n_se
# What the tables and the figures say where the highest `P(winner)` is 0: player 1
# reaches every return in time, so no target and no serve is the best.
TIE_AT_0 = "tie at 0"


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    """
    How much of each experiment to run.

    Reducing a run removes whole runs and lowers `n_samples`, but keeps the
    cells of each map, so a reduced run compares cell by cell with a full one.
    """

    # Sports to run.
    sports: Tuple[str, ...]
    # Grid `(n_x, n_y)` of a map, per sport.
    grid_size: Dict[str, Tuple[int, int]]
    # Monte Carlo samples per target.
    n_samples: int
    # Serve sides of the corners.
    sides: Tuple[str, ...]
    # Named serves of the corners, e.g., "T-deep".
    serve_names: Tuple[str, ...]
    # Keep every `sweep_step`-th value of a sweep; both ends are always kept.
    sweep_step: int
    # Keep every `serve_map_step`-th point per axis of the 0.5 m serve grid.
    serve_map_step: int
    # Settings of the serve maps, e.g., "fast_p1".
    serve_map_names: Tuple[str, ...]
    # Factors of the speed scaling check.
    ks: Tuple[float, ...]
    # Random settings of the speed scaling check.
    n_random: int
    # Ratios `r = v_p / v_b` of the speed grid.
    r_values: Tuple[float, ...]
    # Factors of both spreads of the error sweep.
    error_factors: Tuple[float, ...]
    # Monte Carlo samples per target, and seeds, of the error sweep.
    error_n_samples: int
    error_seeds: Tuple[int, ...]
    # Smallest distances of the targets from the net in the error sweep.
    error_min_depth_m: Tuple[float, ...]


def get_experiment_config(run_full: bool) -> ExperimentConfig:
    """
    Get how much of each experiment to run.

    The reduced runs have about 500 maps instead of about 1,550. A map costs
    about the same with 2,000 and 5,000 samples, so the time comes from the
    number of maps; the lower `n_samples` gives an independent check of the
    full results. The 324 full maps of the error sweep have 200,000 samples, and
    take most of the time.

    :param run_full: True for the full runs used in the paper, False for the
        reduced runs that take a few minutes
    :return: the configuration
    """
    _LOG.debug(hprint.to_str("run_full"))
    hdbg.dassert_isinstance(run_full, bool, "run_full must be a bool")
    run = _CONFIG.notebook_05.full if run_full else _CONFIG.notebook_05.reduced
    config = ExperimentConfig(
        grid_size=rosfrsnrs0spu.HEATMAP_GRID_SIZE, **dataclasses.asdict(run)
    )
    return config


# #############################################################################
# MapConfig
# #############################################################################


@dataclasses.dataclass(frozen=True)
class MapConfig:
    """
    Settings of one `P(winner)` map.

    The fields have the names and the order of the settings string of Cell 2.1.
    A sweep is a list of these, each built with `dataclasses.replace()`.
    """

    # "Tennis" or "Pickleball".
    sport: str
    # Side player 1 serves from, "deuce" or "ad".
    side: str
    # Where the serve lands, in meters.
    x1: float
    y1: float
    # Spread of the return, in meters.
    std_x2: float
    std_y2: float
    # Speed of the return, in m/s.
    ball_speed: float
    # Reaction time in seconds, and speed in m/s, of player 1.
    t_r: float
    v_p: float
    # Seed of the samples.
    seed: int
    # Grid of the map, and samples per target.
    n_x: int
    n_y: int
    n_samples: int
    # Distance of player 2's contact point from the net in meters, on the line
    # of the serve; `None` if they hit from where the serve lands.
    contact_y: Optional[float]
    # How long after the landing player 1 can still meet the ball, in seconds;
    # 0 if the point ends at the first bounce.
    t_b: float
    # Speed of the ball after the bounce over the one before; no effect with
    # `t_b = 0`.
    c: float

    def __post_init__(self) -> None:
        """
        Validate the names; `compute_winner_heatmap()` checks the numbers.
        """
        hdbg.dassert_in(self.sport, _SPORTS, "Unknown sport")
        hdbg.dassert_in(self.side, ("deuce", "ad"), "Unknown side")


_MAP_SETTINGS = tuple(field.name for field in dataclasses.fields(MapConfig))
# The settings that a settings string from before #1251 does not have.
_RETURN_SETTINGS = ("contact_y", "t_b", "c")


def get_default_map_config(
    sport_name: str,
    *,
    n_samples: int = rosfrsnrs0spu.HEATMAP_N_SAMPLES,
    model: str = "",
) -> MapConfig:
    """
    Get the default settings of Cell 2.1 for a sport.

    :param sport_name: "Tennis" or "Pickleball"
    :param n_samples: Monte Carlo samples per target
    :param model: name of the model in `racket_config.yaml`, e.g.,
        "serve_landing"; empty for the one that runs
    :return: the settings, e.g., `MapConfig(sport="Tennis", side="deuce",
        x1=-2.1, ..., n_samples=5000, ...)`
    """
    _LOG.debug(hprint.to_str("sport_name n_samples model"))
    hdbg.dassert_in(sport_name, _SPORTS, "Unknown sport")
    defaults = _CONFIG.map_defaults
    x1, y1 = _CONFIG.get_sport(sport_name).serve.get_xy(
        defaults.serve_name, defaults.side
    )
    n_x, n_y = rosfrsnrs0spu.HEATMAP_GRID_SIZE[sport_name]
    return_params = rosfrsnrs0spu.get_return_params(sport_name, model=model)
    map_config = MapConfig(
        sport=sport_name,
        side=defaults.side,
        x1=x1,
        y1=y1,
        std_x2=defaults.std_x2_m,
        std_y2=defaults.std_y2_m,
        ball_speed=rosfrsnrs0spu.WINNER_BALL_SPEED_MPS[sport_name],
        t_r=_CONFIG.player.reaction_time_s,
        v_p=_CONFIG.get_model(model).move_speed_mps,
        seed=defaults.seed,
        n_x=n_x,
        n_y=n_y,
        n_samples=n_samples,
        contact_y=return_params.contact_y_m,
        t_b=return_params.t_b_s,
        c=return_params.bounce_speed_ratio,
    )
    return map_config


def get_default_settings(
    sport_name: str,
    *,
    n_samples: int = rosfrsnrs0spu.HEATMAP_N_SAMPLES,
    model: str = "",
) -> Dict[str, Any]:
    """
    Get `get_default_map_config()` as a dictionary that can change.

    :param sport_name: "Tennis" or "Pickleball"
    :param n_samples: Monte Carlo samples per target
    :param model: name of the model, as in `get_default_map_config()`
    :return: settings with the keys of the settings string, e.g., `{"sport":
        "Tennis", "side": "deuce", "x1": -2.1, ..., "c": 0.6}`
    """
    _LOG.debug(hprint.to_str("sport_name n_samples model"))
    settings = dataclasses.asdict(
        get_default_map_config(sport_name, n_samples=n_samples, model=model)
    )
    return settings


def settings_to_string(map_config: MapConfig) -> str:
    """
    Build the settings string of Cell 2.1 with the widget's own function.

    :param map_config: settings, e.g., from `get_default_map_config()`
    :return: e.g., "sport=Tennis side=deuce x1=-2.1 y1=3.2 std_x2=0.5
        std_y2=1.0 ball_speed=25.0 t_r=0.2 v_p=3.0 seed=1 n_x=10 n_y=15
        n_samples=5000 contact_y=12.9 t_b=0.0 c=0.6"
    """
    _LOG.debug(hprint.to_str("map_config"))
    text: str = rosfrsnrs0spu.build_settings_string(
        map_config.sport,
        map_config.side,
        (map_config.x1, map_config.y1),
        (map_config.std_x2, map_config.std_y2),
        map_config.ball_speed,
        map_config.t_r,
        map_config.v_p,
        map_config.seed,
        (map_config.n_x, map_config.n_y),
        map_config.n_samples,
        contact_y_m=map_config.contact_y,
        t_b_s=map_config.t_b,
        bounce_speed_ratio=map_config.c,
    )
    return text


def parse_settings_string(text: str) -> MapConfig:
    """
    Parse a settings string of Cell 2.1 back into settings.

    A string with none of `contact_y`, `t_b`, and `c` is a map of the only model
    before #1251: player 2 hits from where the serve lands, and the point ends
    at the first bounce, so `c` has no effect.

    :param text: e.g., "sport=Tennis side=deuce x1=-2.1 ... c=0.6"
    :return: the settings, the inverse of `settings_to_string()`
    """
    _LOG.debug(hprint.to_str("text"))
    settings: Dict[str, Any] = dict(item.split("=", 1) for item in text.split())
    if not set(_RETURN_SETTINGS) & settings.keys():
        settings["contact_y"] = "none"
        settings["t_b"] = 0.0
        settings["c"] = rosfrsnrs0spu.DEFAULT_BOUNCE_SPEED_RATIO
    hdbg.dassert_set_eq(settings.keys(), _MAP_SETTINGS, "Unexpected settings")
    is_landing = settings["contact_y"] == "none"
    settings["contact_y"] = None if is_landing else float(settings["contact_y"])
    for name in (
        "x1",
        "y1",
        "std_x2",
        "std_y2",
        "ball_speed",
        "t_r",
        "v_p",
        "t_b",
        "c",
    ):
        settings[name] = float(settings[name])
    for name in ("seed", "n_x", "n_y", "n_samples"):
        settings[name] = int(settings[name])
    map_config = MapConfig(**settings)
    # The string round trips exactly: `repr()` of each float reads back as the
    # same float.
    hdbg.dassert_eq(settings_to_string(map_config), text)
    return map_config


# #############################################################################
# One run
# #############################################################################


def _get_hitter_xy(map_config: MapConfig) -> Tuple[float, float]:
    """
    Find where player 2 hits the return of a map.

    :param map_config: settings, e.g., from `get_default_map_config()`
    :return: the contact point of `compute_contact_point()`
    """
    hitter_xy: Tuple[float, float] = rosfrsnrs0spu.compute_contact_point(
        (map_config.x1, map_config.y1),
        map_config.side,
        map_config.contact_y,
        _SPORTS[map_config.sport].court,
    )
    return hitter_xy


def _compute_map(map_config: MapConfig) -> pd.DataFrame:
    """
    Compute the winner heatmap of one set of settings.

    :param map_config: settings, e.g., from `get_default_map_config()`
    :return: the map of `compute_winner_heatmap()`
    """
    _LOG.debug(hprint.to_str("map_config"))
    heatmap = rosfrsnrs0spu.compute_winner_heatmap(
        _get_hitter_xy(map_config),
        (map_config.std_x2, map_config.std_y2),
        map_config.ball_speed,
        map_config.t_r,
        map_config.v_p,
        _SPORTS[map_config.sport].court,
        map_config.n_x,
        map_config.n_y,
        map_config.n_samples,
        map_config.seed,
        t_b_s=map_config.t_b,
        bounce_speed_ratio=map_config.c,
    )
    return heatmap


def _dassert_legal_serve(map_config: MapConfig) -> None:
    """
    Check that the serve of `map_config` is in the legal box.

    :param map_config: settings, e.g., from `get_default_map_config()`
    """
    _, fault = rosfrsnrs0spu.check_serve(
        map_config.side,
        map_config.x1,
        map_config.y1,
        _SPORTS[map_config.sport].court,
    )
    hdbg.dassert_eq(fault, "", "The serve must be legal: %s", map_config)


def _summarize_map(
    map_config: MapConfig, heatmap: pd.DataFrame
) -> Dict[str, Any]:
    """
    Summarize a map: its highest value, best target, and best region.

    :param map_config: settings of the map
    :param heatmap: the map, from `compute_winner_heatmap()`
    :return: the settings string, and:
        - `best_*`: the marked best target and its statistics
        - `max_p_winner`, `max_p_winner_se`: the highest `P(winner)`
        - `mean_p_winner`: the mean over the cells of the half
        - `n_region_cells`, `region_centroid_*`: the best region
    """
    best = rosfrsnrs0spu.find_best_target(heatmap)
    region = heatmap[rosfrsnrs0spu.find_best_region(heatmap)]
    # The marked target is one cell of the map: its own `P(in)`, `P(reached)`.
    is_best = (heatmap["x_m"] == best["x_m"]) & (heatmap["y_m"] == best["y_m"])
    best_row = heatmap[is_best].iloc[0]
    summary = {
        "settings": settings_to_string(map_config),
        "best_x": best["x_m"],
        "best_y": best["y_m"],
        "best_p_winner": best["p_winner"],
        "best_p_winner_se": best["p_winner_se"],
        "best_p_in": float(best_row["p_in"]),
        "best_p_reached": float(best_row["p_reached"]),
        "max_p_winner": best["max_p_winner"],
        "max_p_winner_se": best["max_p_winner_se"],
        "mean_p_winner": float(heatmap["p_winner"].mean()),
        "n_region_cells": best["n_region_cells"],
        "n_cells": len(heatmap),
        "region_centroid_x": float(region["x_m"].mean()),
        "region_centroid_y": float(region["y_m"].mean()),
    }
    return summary


def compute_run(map_config: MapConfig) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Compute the map of one set of settings and summarize it.

    :param map_config: settings, e.g., from `get_default_map_config()`, with a
        legal serve
    :return: the summary of `_summarize_map()`, and the map
    """
    _LOG.debug(hprint.to_str("map_config"))
    _dassert_legal_serve(map_config)
    heatmap = _compute_map(map_config)
    summary = _summarize_map(map_config, heatmap)
    return summary, heatmap


def _run_specs(specs: List[Dict[str, Any]], *, desc: str) -> pd.DataFrame:
    """
    Run a list of specs.

    :param specs: the runs, each with `run_id`, `experiment`, `group`,
        `serve_name`, `sweep_var`, and `map_config`
    :param desc: label of the progress bar
    :return: one row per run: the spec, the settings, and the summary
    """
    _LOG.debug(hprint.to_str("len(specs) desc"))
    rows = []
    for spec in tqdm(specs, desc=desc):
        summary, _ = compute_run(spec["map_config"])
        row = {
            name: value for name, value in spec.items() if name != "map_config"
        }
        row.update(dataclasses.asdict(spec["map_config"]))
        row.update(summary)
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def _get_base_map_config(sport_name: str, config: ExperimentConfig) -> MapConfig:
    """
    Get the default settings of a sport, with the grid and the samples of a run.

    :param sport_name: "Tennis" or "Pickleball"
    :param config: how much to run
    :return: the settings
    """
    n_x, n_y = config.grid_size[sport_name]
    map_config = dataclasses.replace(
        get_default_map_config(sport_name, n_samples=config.n_samples),
        n_x=n_x,
        n_y=n_y,
    )
    return map_config


def _apply_named_settings(
    map_config: MapConfig, settings: racket_config.SettingsConfig
) -> MapConfig:
    """
    Change what some named settings list, and keep the rest.

    :param map_config: settings of a map
    :param settings: named settings of `racket_config.yaml`, e.g., "fast_p1"
    :return: the new settings
    """
    update: Dict[str, Any] = {
        "v_p": settings.v_p_mps,
        "ball_speed": settings.ball_speed_mps,
        "std_x2": settings.std_x2_m,
        "std_y2": settings.std_y2_m,
        "seed": settings.seed,
    }
    if settings.serve_name is not None:
        serve = _CONFIG.get_sport(map_config.sport).serve
        update["x1"], update["y1"] = serve.get_xy(
            settings.serve_name, map_config.side
        )
    update = {name: value for name, value in update.items() if value is not None}
    new_map_config = dataclasses.replace(map_config, **update)
    return new_map_config


# #############################################################################
# Part 1: One setting at a time
# #############################################################################


def get_sweep_values(
    sport_name: str, *, sweep_step: int = 1
) -> Dict[str, List[float]]:
    """
    Get the values of each setting to sweep, on the slider steps of Cell 2.1.

    :param sport_name: "Tennis" or "Pickleball"
    :param sweep_step: keep every `sweep_step`-th value; the first and the
        last value are always kept
    :return: values per setting, e.g., `{"ball_speed": [5.0, ...], "v_p": ...}`
    """
    _LOG.debug(hprint.to_str("sport_name sweep_step"))
    hdbg.dassert_in(sport_name, _SPORTS, "Unknown sport")
    hdbg.dassert_lte(1, sweep_step, "sweep_step must be positive")
    sweep_config = _CONFIG.notebook_05
    sweeps = {
        "ball_speed": _CONFIG.get_sport(sport_name).sweep_ball_speed_mps,
        "v_p": sweep_config.sweep_v_p_mps,
        "t_r": sweep_config.sweep_t_r_s,
        "std_x2": sweep_config.sweep_std_m,
        "std_y2": sweep_config.sweep_std_m,
    }
    sweep_values = {}
    for var, values in sweeps.items():
        kept = list(values[::sweep_step])
        # The ends of a sweep are the most informative values.
        if kept[-1] != values[-1]:
            kept = kept + [values[-1]]
        sweep_values[var] = kept
    return sweep_values


def run_sweep(
    map_config: MapConfig,
    var: str,
    values: Sequence[float],
    base_name: str,
) -> pd.DataFrame:
    """
    Vary one setting, keeping the others fixed.

    Every run uses the same seed: common random numbers, so a change between 2
    values comes from the setting and not from sampling noise.

    :param map_config: the settings kept fixed, e.g., from
        `get_default_map_config()`
    :param var: the setting to vary, e.g., "v_p"
    :param values: its values, e.g., `[0.0, 1.5, 6.0]`
    :param base_name: name of the fixed settings, e.g., "defaults"
    :return: one row per value, as in `_run_specs()`
    """
    _LOG.debug(hprint.to_str("var values base_name"))
    hdbg.dassert_in(var, _MAP_SETTINGS, "Unknown setting")
    hdbg.dassert_lte(1, len(values), "There must be at least 1 value")
    sport_tag = map_config.sport.lower()
    updates: List[Dict[str, Any]] = [{var: value} for value in values]
    specs = [
        {
            "run_id": f"sweep_{base_name}_{sport_tag}_{var}_{value:g}",
            "experiment": f"sweep_{base_name}",
            "group": var,
            "serve_name": "",
            "sweep_var": var,
            "map_config": dataclasses.replace(map_config, **update),
        }
        for value, update in zip(values, updates)
    ]
    df = _run_specs(specs, desc=f"{sport_tag} {base_name} {var}")
    return df


def run_all_sweeps(config: ExperimentConfig) -> pd.DataFrame:
    """
    Run every sweep, around the defaults and around a fast player 1.

    :param config: how much to run
    :return: one row per run, as in `run_sweep()`
    """
    _LOG.debug(hprint.to_str("config"))
    bases: Dict[str, Dict[str, Any]] = {
        "defaults": {},
        "fast_p1": {"v_p": V_P_MAX_MPS},
    }
    dfs = []
    for sport_name in config.sports:
        sweeps = get_sweep_values(sport_name, sweep_step=config.sweep_step)
        for base_name, update in bases.items():
            map_config = dataclasses.replace(
                _get_base_map_config(sport_name, config), **update
            )
            for var, values in sweeps.items():
                # The `v_p` sweep is the same around both bases.
                if base_name == "fast_p1" and var == "v_p":
                    continue
                dfs.append(run_sweep(map_config, var, values, base_name))
    sweeps_df = pd.concat(dfs, ignore_index=True)
    return sweeps_df


# Order and colors of the charts: one color per sport.
_SWEEP_VARS = ("ball_speed", "v_p", "t_r", "std_x2", "std_y2")
_SPORT_COLORS = {"Tennis": "#2a78d6", "Pickleball": "#eb6834"}


def plot_sweeps(sweeps: pd.DataFrame, experiment: str) -> Figure:
    """
    Plot how the best value and the best region move with each setting.

    One row per swept setting; columns: the highest `P(winner)` with a 2 SE
    band, the fraction of cells in the best region, and the region centroid
    `y` (negative on player 1's half).

    :param sweeps: the rows of `run_all_sweeps()`
    :param experiment: "sweep_defaults" or "sweep_fast_p1"
    :return: the figure
    """
    _LOG.debug(hprint.to_str("experiment"))
    hdbg.dassert_in(experiment, set(sweeps["experiment"]), "Unknown experiment")
    runs = sweeps[sweeps["experiment"] == experiment]
    variables = [var for var in _SWEEP_VARS if var in set(runs["sweep_var"])]
    fig: Figure
    fig, axes = plt.subplots(
        len(variables), 3, figsize=(14, 2.6 * len(variables)), squeeze=False
    )
    for i, var in enumerate(variables):
        for sport_name, color in _SPORT_COLORS.items():
            grp = runs[
                (runs["sweep_var"] == var) & (runs["sport"] == sport_name)
            ]
            grp = grp.sort_values(var)
            x = grp[var].to_numpy()
            p = grp["max_p_winner"].to_numpy()
            se = grp["max_p_winner_se"].to_numpy()
            style: Dict[str, Any] = {"color": color, "lw": 1.5, "ms": 4}
            axes[i, 0].plot(x, p, "o-", label=sport_name, **style)
            axes[i, 0].fill_between(
                x, p - 2 * se, p + 2 * se, color=color, alpha=0.2
            )
            axes[i, 1].plot(
                x, grp["n_region_cells"] / grp["n_cells"], "o-", **style
            )
            axes[i, 2].plot(x, grp["region_centroid_y"], "o-", **style)
        axes[i, 0].set_ylabel(f"sweep of {var}", fontsize=10, fontweight="bold")
        for j in range(3):
            axes[i, j].set_xlabel(var)
            axes[i, j].grid(alpha=0.3)
        axes[i, 0].set_title("highest P(winner), +- 2 SE", fontsize=10)
        axes[i, 1].set_title("best region, fraction of the cells", fontsize=10)
        axes[i, 2].set_title("best region centroid y (m)", fontsize=10)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(
        f"{experiment}: one setting at a time, the others at their base values",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


def plot_montage(
    map_configs: Sequence[MapConfig],
    titles: Sequence[str],
    suptitle: str,
) -> Figure:
    """
    Plot several maps side by side, cropped to player 1's half.

    A map where the highest `P(winner)` is 0 has no star and no outline, and its
    title says `TIE_AT_0`.

    :param map_configs: the settings of each map, left to right, all for the
        same sport
    :param titles: one title per map
    :param suptitle: title of the figure, e.g., with the fixed settings
    :return: the figure
    """
    _LOG.debug(hprint.to_str("titles suptitle"))
    hdbg.dassert_eq(len(map_configs), len(titles), "One title per map")
    hdbg.dassert_lte(2, len(titles), "A montage has at least 2 maps")
    fig: Figure
    fig, axes = plt.subplots(
        1, len(titles), figsize=(3.6 * len(titles), 5.5), squeeze=False
    )
    for ax, map_config, title in zip(axes[0], map_configs, titles):
        court = _SPORTS[map_config.sport].court
        summary, heatmap = compute_run(map_config)
        has_best = summary["max_p_winner"] > 0
        rosfrsnrs0spu.plot_winner_heatmap(
            ax,
            heatmap,
            court,
            _get_hitter_xy(map_config),
            mark_best=has_best,
        )
        ax.get_legend().remove()
        ax.set_ylim(-court.length_m / 2 - 1, 1.0)
        if has_best:
            result = (
                f"best {summary['max_p_winner']:.3f}, region"
                f" {summary['n_region_cells']} cells"
            )
        else:
            result = f"{TIE_AT_0}, no best target"
        ax.set_title(f"{title}\n{result}", fontsize=10)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


# Tolerance for a cell whose edge is on a line, in meters.
_EDGE_TOL_M = 1e-9


def find_middle_cells(
    targets: pd.DataFrame, court: racket_params.CourtGeometry
) -> np.ndarray:
    """
    Find the middle of player 1's half: the cells that touch its exact center.

    This is what "the middle" means in these notebooks. It is 2 cells: side by
    side in tennis, and one behind the other in pickleball. The exact center,
    `(0, -L/4)`, is on the edge between them, so its `P(winner)` is another
    number, lower than the best of the 2 cells in pickleball.

    :param targets: a grid with the edges of its cells, e.g., from
        `compute_winner_heatmap()`
    :param court: court geometry, the same as for `targets`
    :return: boolean array, one value per row of `targets`
    """
    _LOG.debug(hprint.to_str("targets.shape court"))
    center_y = -court.length_m / 4
    # A cell touches the center if the center is inside it or on its edge.
    is_middle: np.ndarray = (
        (targets["x_min"] <= _EDGE_TOL_M)
        & (targets["x_max"] >= -_EDGE_TOL_M)
        & (targets["y_min"] <= center_y + _EDGE_TOL_M)
        & (targets["y_max"] >= center_y - _EDGE_TOL_M)
    ).to_numpy()
    hdbg.dassert_lte(1, int(is_middle.sum()), "No cell touches the center")
    return is_middle


def _compare_with_middle(
    heatmap: pd.DataFrame,
    court: racket_params.CourtGeometry,
    min_depth_m: float,
) -> Dict[str, Any]:
    """
    Compare the best target of a map with the middle and with the center line.

    Only the targets at least `min_depth_m` from the net count.

    :param heatmap: a full grid from `compute_winner_heatmap()`
    :param court: court geometry, the same as for `heatmap`
    :param min_depth_m: smallest distance of the center of a cell from the net
    :return:
        - `best_p_winner`, `off_center_m`, `depth_m`: the target with the
          highest `P(winner)`, and its distances from the center line and from
          the net
        - `loss_points`: what the best cell of `find_middle_cells()` loses
          against it, in percentage points; NaN if they are too close to the net
        - `gain_points`: what it gains over the best cell on the center line
        - `is_middle_best`: whether a cell of the middle is in the best region
        - `n_region_cells`: the size of the best region
    """
    is_far = heatmap["y_m"] <= -min_depth_m
    hdbg.dassert(is_far.any(), "No target is %s m from the net", min_depth_m)
    cells = heatmap[is_far]
    is_middle = find_middle_cells(heatmap, court)[is_far]
    # The cells that touch the center line, as for the middle.
    is_line = (cells["x_min"] <= _EDGE_TOL_M) & (cells["x_max"] >= -_EDGE_TOL_M)
    p_winner = cells["p_winner"]
    best = cells.loc[p_winner.idxmax()]
    in_region = rosfrsnrs0spu.find_best_region(cells)
    row = {
        "best_p_winner": best["p_winner"],
        "off_center_m": abs(best["x_m"]),
        "depth_m": -best["y_m"],
        # The highest of no cell is NaN.
        "loss_points": 100 * (best["p_winner"] - p_winner[is_middle].max()),
        "gain_points": 100 * (best["p_winner"] - p_winner[is_line].max()),
        "is_middle_best": bool((in_region & is_middle).any()),
        "n_region_cells": int(in_region.sum()),
    }
    return row


def _compare_maps_with_middle(
    specs: Sequence[Tuple[Dict[str, Any], MapConfig]],
    min_depths_m: Sequence[float],
    *,
    desc: str,
) -> pd.DataFrame:
    """
    Compare the best target with the middle on a list of maps.

    :param specs: for each map, the columns that describe it, e.g., `{"sport":
        "Tennis", "serve_name": "T-deep"}`, and its settings
    :param min_depths_m: smallest distances of the targets from the net
    :param desc: label of the progress bar
    :return: one row per map and smallest distance: the columns of the map,
        `min_depth_m`, and the output of `_compare_with_middle()`
    """
    _LOG.debug(hprint.to_str("len(specs) min_depths_m desc"))
    rows = []
    for columns, map_config in tqdm(specs, desc=desc):
        _, heatmap = compute_run(map_config)
        court = _SPORTS[map_config.sport].court
        for min_depth_m in min_depths_m:
            rows.append(
                {
                    **columns,
                    "min_depth_m": min_depth_m,
                    **_compare_with_middle(heatmap, court, min_depth_m),
                }
            )
    df = pd.DataFrame(rows)
    return df


def run_middle_loss(config: ExperimentConfig) -> pd.DataFrame:
    """
    Measure what aiming at the middle loses against the best target.

    The runs are the 9 named deuce serves, at every speed of player 1 of
    `racket_config.yaml` with the most samples, and at the default speed with
    every number of samples and seed.

    :param config: the sports and the grid of the maps
    :return: one row per sport, `v_p`, `n_samples`, `seed`, serve, and
        `min_depth_m`, with the output of `_compare_with_middle()`
    """
    _LOG.debug(hprint.to_str("config"))
    params = _CONFIG.notebook_05.middle_loss
    specs = []
    for sport_name in config.sports:
        base = _get_base_map_config(sport_name, config)
        # The settings of the main tables, then the ones that change only the
        # samples; `dict.fromkeys()` drops what is in both, and keeps the order.
        settings = [
            (v_p, params.n_samples[-1], params.seeds[0])
            for v_p in params.v_p_mps
        ] + [
            (base.v_p, n_samples, seed)
            for n_samples in params.n_samples
            for seed in params.seeds
        ]
        serves = get_serves(sport_name, "deuce", racket_config.SERVE_NAMES)
        for v_p, n_samples, seed in dict.fromkeys(settings):
            for name, x1, y1 in serves:
                map_config = dataclasses.replace(
                    base,
                    x1=x1,
                    y1=y1,
                    v_p=v_p,
                    n_samples=n_samples,
                    seed=seed,
                )
                columns = {
                    "sport": sport_name,
                    "v_p": v_p,
                    "n_samples": n_samples,
                    "seed": seed,
                    "serve_name": name,
                }
                specs.append((columns, map_config))
    df = _compare_maps_with_middle(specs, params.min_depth_m, desc="middle loss")
    return df


# The columns of `_compare_with_middle()` to summarize over several maps.
_MIDDLE_COLUMNS = (
    "loss_points",
    "gain_points",
    "best_p_winner",
    "off_center_m",
    "depth_m",
    "n_region_cells",
)


def _get_middle_aggs(funcs: Dict[str, str]) -> Dict[str, Tuple[str, str]]:
    """
    Get how to summarize the columns of `_compare_with_middle()`.

    :param funcs: the functions, per suffix, e.g., `{"low": "min"}`
    :return: the arguments of `agg()`, e.g., `{"loss_points_low":
        ("loss_points", "min"), ...}`
    """
    aggs = {
        f"{column}_{name}": (column, func)
        for column in _MIDDLE_COLUMNS
        for name, func in funcs.items()
    }
    return aggs


def summarize_middle_loss(losses: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize `run_middle_loss()` over the serves.

    :param losses: the rows of `run_middle_loss()`
    :return: one row per sport, `v_p`, `n_samples`, `seed`, and `min_depth_m`:
        - `n_serves`, `n_middle_best`: the serves, and how many have the middle
          in their best region
        - `*_low`, `*_high`: the lowest and the highest value over the serves of
          each column, e.g., `loss_points_low`
    """
    _LOG.debug(hprint.to_str("losses.shape"))
    hdbg.dassert_lte(1, len(losses), "There must be at least 1 run")
    df = losses.groupby(
        ["sport", "v_p", "n_samples", "seed", "min_depth_m"],
        sort=False,
        as_index=False,
    ).agg(
        n_serves=("is_middle_best", "size"),
        n_middle_best=("is_middle_best", "sum"),
        **_get_middle_aggs({"low": "min", "high": "max"}),
    )
    return df


def run_error_sweep(config: ExperimentConfig) -> pd.DataFrame:
    """
    Measure how the best target moves as the error of the return grows.

    Both default spreads, across and along the court, are multiplied by the same
    factor. The runs are the 9 named deuce serves, for every factor and seed.

    :param config: the sports, the grid of the maps, and the `error_*` settings
    :return: one row per sport, `factor`, `seed`, serve, and `min_depth_m`, with
        the output of `_compare_with_middle()`
    """
    _LOG.debug(hprint.to_str("config"))
    specs = []
    for sport_name in config.sports:
        base = _get_base_map_config(sport_name, config)
        serves = get_serves(sport_name, "deuce", racket_config.SERVE_NAMES)
        for factor, seed, (name, x1, y1) in itertools.product(
            config.error_factors, config.error_seeds, serves
        ):
            map_config = dataclasses.replace(
                base,
                x1=x1,
                y1=y1,
                std_x2=base.std_x2 * factor,
                std_y2=base.std_y2 * factor,
                n_samples=config.error_n_samples,
                seed=seed,
            )
            columns = {
                "sport": sport_name,
                "factor": factor,
                "std_x2": map_config.std_x2,
                "std_y2": map_config.std_y2,
                "n_samples": config.error_n_samples,
                "seed": seed,
                "serve_name": name,
            }
            specs.append((columns, map_config))
    df = _compare_maps_with_middle(
        specs, config.error_min_depth_m, desc="error sweep"
    )
    return df


def summarize_error_sweep(errors: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize `run_error_sweep()` over the serves and the seeds.

    :param errors: the rows of `run_error_sweep()`
    :return: one row per sport, `min_depth_m`, and `factor`:
        - `n_maps`, `n_middle_best`: the maps, and how many have the middle in
          their best region
        - `*_low`, `*_median`, `*_high`: the range and the median over the maps of
          each column, e.g., `loss_points_median`
    """
    _LOG.debug(hprint.to_str("errors.shape"))
    hdbg.dassert_lte(1, len(errors), "There must be at least 1 run")
    df = errors.groupby(
        ["sport", "min_depth_m", "factor"], sort=False, as_index=False
    ).agg(
        n_maps=("is_middle_best", "size"),
        n_middle_best=("is_middle_best", "sum"),
        **_get_middle_aggs({"low": "min", "median": "median", "high": "max"}),
    )
    return df


# #############################################################################
# Part 2: Corners and the best serve
# #############################################################################


def get_serves(
    sport_name: str, side: str, serve_names: Sequence[str]
) -> List[Tuple[str, float, float]]:
    """
    Get the named serves of a side.

    :param sport_name: "Tennis" or "Pickleball"
    :param side: "deuce" or "ad"
    :param serve_names: names of the serves, e.g., `["T-deep"]`
    :return: `(name, x1, y1)`, e.g., `("T-deep", -0.3, 6.1)`
    """
    _LOG.debug(hprint.to_str("sport_name side serve_names"))
    hdbg.dassert_in(sport_name, _SPORTS, "Unknown sport")
    serve = _CONFIG.get_sport(sport_name).serve
    serves = []
    for name in serve_names:
        x1, y1 = serve.get_xy(name, side)
        serves.append((name, x1, y1))
    return serves


def _get_corner_values(
    sport_name: str,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Get the slider ends and the defaults of the ball speed and of `v_p`.

    :param sport_name: "Tennis" or "Pickleball"
    :return: the ball speeds and the `v_p` values, each keyed by "min", "def",
        and "max"
    """
    defaults = get_default_map_config(sport_name)
    ball_speeds = {
        "min": BALL_SPEED_MIN_MPS,
        "def": defaults.ball_speed,
        "max": _SPORTS[sport_name].max_ball_speed_mps,
    }
    v_ps = {"min": V_P_MIN_MPS, "def": defaults.v_p, "max": V_P_MAX_MPS}
    return ball_speeds, v_ps


def run_corners(config: ExperimentConfig) -> pd.DataFrame:
    """
    Run the corners: serves x ball speed x `v_p`, per side and sport.

    :param config: how much to run
    :return: one row per run, as in `_run_specs()`; `group` names the corner,
        e.g., "ball=min v_p=max"
    """
    _LOG.debug(hprint.to_str("config"))
    specs = []
    for sport_name in config.sports:
        ball_speeds, v_ps = _get_corner_values(sport_name)
        base = _get_base_map_config(sport_name, config)
        for side in config.sides:
            for name, x1, y1 in get_serves(sport_name, side, config.serve_names):
                for ball_name, ball_speed in ball_speeds.items():
                    for v_p_name, v_p in v_ps.items():
                        run_id = (
                            f"corner_{sport_name.lower()}_{side}_{name}"
                            f"_ball{ball_name}_vp{v_p_name}"
                        )
                        specs.append(
                            {
                                "run_id": run_id,
                                "experiment": "corners",
                                "group": f"ball={ball_name} v_p={v_p_name}",
                                "serve_name": name,
                                "sweep_var": "",
                                "map_config": dataclasses.replace(
                                    base,
                                    side=side,
                                    x1=x1,
                                    y1=y1,
                                    ball_speed=ball_speed,
                                    v_p=v_p,
                                ),
                            }
                        )
    df = _run_specs(specs, desc="corners")
    return df


def _count_serves_at_0(runs: pd.DataFrame) -> int:
    """
    Count the serves that player 2 cannot win a point after.

    :param runs: one row per serve, with its `max_p_winner`
    :return: how many have a `max_p_winner` of 0; with 2 or more, none of them
        is the best serve
    """
    n_serves = int((runs["max_p_winner"] == 0).sum())
    return n_serves


def find_best_serves(corners: pd.DataFrame) -> pd.DataFrame:
    """
    Find the best serve for player 1 in each corner.

    The best serve has the lowest highest `P(winner)`: player 2's best answer
    is the weakest. Another serve is tied with it if its value is within 2
    standard errors of the difference, as for the best region.

    :param corners: the rows of `run_corners()`
    :return: one row per sport, side, and corner, with `best_serve`, its
        `max_p_winner`, the highest value over the serves, and `n_tied`, the
        number of serves tied with the best one, itself included; `best_serve`
        is `TIE_AT_0` if 2 or more serves have a `max_p_winner` of 0
    """
    _LOG.debug(hprint.to_str("corners.shape"))
    hdbg.dassert_lte(1, len(corners), "There must be at least 1 run")
    rows = []
    for (sport, side, group), grp in corners.groupby(
        ["sport", "side", "group"], sort=False
    ):
        best = grp.loc[grp["max_p_winner"].idxmin()]
        gap = grp["max_p_winner"] - best["max_p_winner"]
        gap_se = np.hypot(grp["max_p_winner_se"], best["max_p_winner_se"])
        is_tie_at_0 = _count_serves_at_0(grp) > 1
        rows.append(
            {
                "sport": sport,
                "side": side,
                "corner": group,
                "best_serve": TIE_AT_0 if is_tie_at_0 else best["serve_name"],
                "max_p_winner": best["max_p_winner"],
                "highest_over_serves": grp["max_p_winner"].max(),
                "n_tied": int((gap <= _TIE_N_SE * gap_se).sum()),
            }
        )
    df = pd.DataFrame(rows)
    return df


def _get_text_color(rgba: Tuple[float, float, float, float]) -> str:
    """
    Pick the text color that reads best on a background color.

    :param rgba: the background color
    :return: "black" on a light background, "white" on a dark one
    """
    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    text_color = "black" if luminance > 0.5 else "white"
    return text_color


def _draw_serve_table(ax: Axes, runs: pd.DataFrame, title: str) -> None:
    """
    Draw the table of one sport and side: corners as rows, serves as columns.

    A serve with a highest `P(winner)` of 0 says `TIE_AT_0`.

    :param ax: axes to draw on
    :param runs: the rows of `run_corners()` of one sport and side
    :param title: title of the panel
    """
    corner_order = [
        corner
        for corner in (
            f"ball={ball} v_p={v_p}"
            for ball in ("min", "def", "max")
            for v_p in ("min", "def", "max")
        )
        if corner in set(runs["group"])
    ]
    serve_order = [
        name
        for name in racket_config.SERVE_NAMES
        if name in set(runs["serve_name"])
    ]

    def get_table(column: str) -> np.ndarray:
        table = runs.pivot(index="group", columns="serve_name", values=column)
        values: np.ndarray = table.loc[corner_order, serve_order].to_numpy()
        return values

    values = get_table("max_p_winner")
    ses = get_table("max_p_winner_se")
    means = get_table("mean_p_winner")
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    cmap = plt.get_cmap(rosfrsnrs0spu.HEATMAP_CMAP)
    ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    ax.grid(False)
    for i in range(values.shape[0]):
        i_top = int(np.argmax(values[i]))
        for j in range(values.shape[1]):
            color = _get_text_color(cmap(norm(values[i, j])))
            ax.text(
                j,
                i - 0.12,
                f"{values[i, j]:.3f}" if values[i, j] > 0 else TIE_AT_0,
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )
            ax.text(
                j,
                i + 0.22,
                f"mean {means[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=7,
                color=color,
                fontstyle="italic",
            )
            # Box a serve only if it is lower than the highest of its row and
            # not tied with it.
            gap = values[i, i_top] - values[i, j]
            if gap > _TIE_N_SE * np.hypot(ses[i, i_top], ses[i, j]):
                box = plt.Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="black",
                    lw=2,
                    # A white edge keeps the box visible on every color.
                    path_effects=[
                        mpatheff.withStroke(linewidth=4, foreground="white")
                    ],
                )
                ax.add_patch(box)
    ax.set_xticks(range(len(serve_order)))
    ax.set_xticklabels(serve_order, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(corner_order)))
    ax.set_yticklabels(corner_order, fontsize=9)
    ax.set_title(title, fontsize=12)


def plot_serve_table(corners: pd.DataFrame, sport_name: str) -> Figure:
    """
    Plot the highest `P(winner)` for every named serve and corner.

    One panel per side; rows are the corners, columns the serves. Each cell
    shows the highest `P(winner)` and the mean over the half court. A box marks
    a serve that is lower than the highest value of its row by more than 2
    standard errors of the difference, so a tie within noise has no box.

    :param corners: the rows of `run_corners()`
    :param sport_name: "Tennis" or "Pickleball"
    :return: the figure
    """
    _LOG.debug(hprint.to_str("sport_name"))
    hdbg.dassert_in(sport_name, set(corners["sport"]), "Unknown sport")
    runs = corners[corners["sport"] == sport_name]
    sides = list(runs["side"].unique())
    fig: Figure
    fig, axes = plt.subplots(
        1, len(sides), figsize=(8 * len(sides), 6.5), squeeze=False
    )
    for ax, side in zip(axes[0], sides):
        _draw_serve_table(
            ax, runs[runs["side"] == side], f"{sport_name}, {side} side"
        )
    fig.suptitle(
        f"{sport_name}: highest P(winner) of player 2 per serve (top) and mean"
        " P(winner) over the half court (bottom)\nbox: serve lower than the"
        f" highest value in its row by more than {_TIE_N_SE:g} standard errors"
        " of the difference",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


def run_serve_map(config: ExperimentConfig) -> pd.DataFrame:
    """
    Run the serve maps: the best answer of player 2 for a grid of deuce serves.

    :param config: how much to run
    :return: one row per run, as in `_run_specs()`; `group` names the settings,
        e.g., "fast_p1_slow_ball"
    """
    _LOG.debug(hprint.to_str("config"))
    sensitivity = _CONFIG.notebook_05
    named_settings = {
        settings.name: settings for settings in sensitivity.serve_map_settings
    }
    specs = []
    for sport_name in config.sports:
        court = _SPORTS[sport_name].court
        base = _get_base_map_config(sport_name, config)
        # From the wide serve to the T on a 0.5 m grid, and from the deep serve
        # toward the net, down to 0.2 m past the near edge of the box.
        serve = _CONFIG.get_sport(sport_name).serve
        x_values = np.asarray(
            np.round(
                np.arange(serve.x_wide_m, 0.0, sensitivity.serve_map_step_m), 1
            )
        )
        y_values = np.asarray(
            np.round(
                np.arange(
                    serve.y_deep_m,
                    court.non_volley_zone_m + sensitivity.serve_map_margin_m,
                    -sensitivity.serve_map_step_m,
                ),
                1,
            )
        )
        for map_name in config.serve_map_names:
            map_base = _apply_named_settings(base, named_settings[map_name])
            for x1 in x_values[:: config.serve_map_step]:
                for y1 in y_values[:: config.serve_map_step]:
                    _, fault = rosfrsnrs0spu.check_serve(
                        "deuce", float(x1), float(y1), court
                    )
                    if fault:
                        continue
                    # Adding 0.0 avoids a -0.0 in the settings string.
                    map_config = dataclasses.replace(
                        map_base, x1=float(x1) + 0.0, y1=float(y1)
                    )
                    run_id = (
                        f"servemap_{map_name}_{sport_name.lower()}"
                        f"_x{x1:g}_y{y1:g}"
                    )
                    specs.append(
                        {
                            "run_id": run_id,
                            "experiment": "serve_map",
                            "group": map_name,
                            "serve_name": "",
                            "sweep_var": "",
                            "map_config": map_config,
                        }
                    )
    df = _run_specs(specs, desc="serve map")
    return df


def _draw_serve_map(ax: Axes, runs: pd.DataFrame, court: Any) -> Any:
    """
    Draw one serve map: `P(winner)` by where the serve lands.

    The triangle marks the best serve for player 1. There is none if 2 or more
    serves have a highest `P(winner)` of 0.

    :param ax: axes to draw on
    :param runs: the rows of `run_serve_map()` of one sport and one group
    :param court: court geometry of the sport
    :return: the mesh, for a shared colorbar
    """
    table = runs.pivot(index="y1", columns="x1", values="max_p_winner")
    xs = table.columns.to_numpy()
    ys = table.index.to_numpy()
    # The serve points are the centers of the cells of a regular grid.
    half_dx = np.diff(xs).min() / 2 if len(xs) > 1 else 0.25
    half_dy = np.diff(ys).min() / 2 if len(ys) > 1 else 0.25
    mesh = ax.pcolormesh(
        np.append(xs - half_dx, xs[-1] + half_dx),
        np.append(ys - half_dy, ys[-1] + half_dy),
        np.ma.masked_invalid(table.to_numpy()),
        cmap=rosfrsnrs0spu.HEATMAP_CMAP,
        vmin=0.0,
        vmax=1.0,
        shading="flat",
    )
    ax.grid(False)
    racket_strategy_utils.draw_court(ax, court)
    rosfrsnrs0spu.draw_center_service_line(ax, court)
    best = runs.loc[runs["max_p_winner"].idxmin()]
    worst = runs.loc[runs["max_p_winner"].idxmax()]
    lowest = f"min {best['max_p_winner']:.3f}"
    n_at_0 = _count_serves_at_0(runs)
    if n_at_0 > 1:
        lowest += f", {TIE_AT_0} for {n_at_0} of {len(runs)} serves"
    else:
        lowest += f" at ({best['x1']:g}, {best['y1']:g})"
        # The white edge keeps the marker visible on the dark cells of the map.
        ax.plot(
            best["x1"],
            best["y1"],
            "v",
            ms=12,
            color=rosfrsnrs0spu.HEATMAP_BEST_COLOR,
            markeredgecolor="white",
            label="best serve for player 1",
        )
    ax.set_xlim(-court.width_m / 2 - 0.5, 0.5)
    ax.set_ylim(court.non_volley_zone_m - 0.5, court.length_m / 2 + 0.5)
    ax.set_title(
        f"{best['sport']}, {best['group']}\nball={best['ball_speed']:g}"
        f" v_p={best['v_p']:g}; {lowest}, max {worst['max_p_winner']:.3f}",
        fontsize=9,
    )
    return mesh


def plot_serve_maps(serve_map: pd.DataFrame) -> Figure:
    """
    Plot the highest `P(winner)` of player 2 by where the serve lands.

    One row per sport and one column per group of settings, with one color
    scale from 0 to 1 in all the panels, so flat panels look flat.

    :param serve_map: the rows of `run_serve_map()`
    :return: the figure
    """
    _LOG.debug(hprint.to_str("serve_map.shape"))
    hdbg.dassert_lte(1, len(serve_map), "There must be at least 1 run")
    sports = list(serve_map["sport"].unique())
    groups = list(serve_map["group"].unique())
    fig: Figure
    fig, axes = plt.subplots(
        len(sports),
        len(groups),
        figsize=(4.8 * len(groups) + 1.5, 5.0 * len(sports)),
        squeeze=False,
    )
    meshes = []
    for i, sport_name in enumerate(sports):
        court = _SPORTS[sport_name].court
        for j, group in enumerate(groups):
            is_panel = (serve_map["sport"] == sport_name) & (
                serve_map["group"] == group
            )
            meshes.append(
                _draw_serve_map(axes[i, j], serve_map[is_panel], court)
            )
    fig.suptitle(
        "Best P(winner) player 2 can get, by where the deuce serve lands (the"
        " ad side is the mirror)",
        fontsize=12,
    )
    # One legend below the panels and one colorbar for all of them. A panel with a
    # tie at 0 has no marker, so the legend is the one of a panel that has it.
    legends = [ax.get_legend_handles_labels() for ax in axes.flat]
    legends = [legend for legend in legends if legend[0]]
    if legends:
        fig.legend(*legends[0], loc="lower center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 0.92, 1))
    cax = fig.add_axes((0.93, 0.25, 0.015, 0.5))
    fig.colorbar(
        meshes[-1], cax=cax, label="highest P(winner), same scale in all"
    )
    return fig


# #############################################################################
# Part 3: Speed ratio and reaction time
# #############################################################################


# Columns of a map compared cell by cell.
_MAP_COLUMNS = ("p_winner", "p_winner_se", "p_in", "p_reached")


def check_ratio_invariance(map_config: MapConfig, k: float) -> Dict[str, Any]:
    """
    Compare a map with the map where both speeds are multiplied by `k`.

    Player 1 reaches a landing point at distance `dist`, with flight distance
    `d`, if `dist <= v_p * max(0, d / v_b - t_r)`, which is
    `dist <= max(0, r * d - v_p * t_r)` with `r = v_p / v_b`. The landing points
    do not depend on the speeds. So:
    - With `t_r = 0` the map depends on the speeds only through `r`, and the 2
      maps are identical
    - With `t_r > 0` the reaction distance `v_p * t_r` changes with `k`, and
      the maps differ

    :param map_config: settings, e.g., from `get_default_map_config()`; the serve
        can be anywhere on player 2's half
    :param k: the factor, positive, e.g., 2.0
    :return: `max_diff`, the largest cell difference over the columns of
        `_MAP_COLUMNS`, 0.0 for identical maps; the same per column as
        `max_diff_<column>`; `k`; the settings string of the base map; and
        `mean_p_reached`, which shows that the reach rule is exercised
    """
    _LOG.debug(hprint.to_str("map_config k"))
    hdbg.dassert(np.isfinite(k), "k=%s must be finite", k)
    hdbg.dassert_lt(0, k, "k must be positive")
    scaled = dataclasses.replace(
        map_config, v_p=map_config.v_p * k, ball_speed=map_config.ball_speed * k
    )
    heatmap = _compute_map(map_config)
    heatmap_scaled = _compute_map(scaled)
    row: Dict[str, Any] = {"settings": settings_to_string(map_config), "k": k}
    # Same seed and same grid: the 2 maps line up cell by cell.
    for column in _MAP_COLUMNS:
        diff = (heatmap[column] - heatmap_scaled[column]).abs().max()
        row[f"max_diff_{column}"] = float(diff)
    row["max_diff"] = max(row[f"max_diff_{c}"] for c in _MAP_COLUMNS)
    row["mean_p_reached"] = float(heatmap["p_reached"].mean())
    return row


def _get_ratio_map_configs(
    sport_name: str, config: ExperimentConfig
) -> Dict[str, MapConfig]:
    """
    Get the 5 settings of the speed scaling check, all with `t_r = 0`.

    :param sport_name: "Tennis" or "Pickleball"
    :param config: how much to run
    :return: settings per name, e.g., `{"defaults": MapConfig(...), ...}`
    """
    sensitivity = _CONFIG.notebook_05
    base = dataclasses.replace(
        _get_base_map_config(sport_name, config),
        t_r=sensitivity.ratio_check_t_r_s,
    )
    map_configs = {}
    for settings in sensitivity.ratio_check_settings:
        map_config = _apply_named_settings(base, settings)
        if settings.name == racket_config.WIDE_SHORT_SETTINGS:
            # This serve is not a named one.
            sport_config = _CONFIG.get_sport(sport_name)
            map_config = dataclasses.replace(
                map_config,
                x1=sport_config.ratio_check_serve_x_m,
                y1=sport_config.ratio_check_serve_y_m,
            )
        map_configs[settings.name] = map_config
    return map_configs


def run_ratio_checks(config: ExperimentConfig) -> pd.DataFrame:
    """
    Run `check_ratio_invariance()` on 5 settings per sport and on each `k`.

    :param config: how much to run
    :return: one row per pair of maps, with `sport` and `setting`
    """
    _LOG.debug(hprint.to_str("config"))
    rows = []
    for sport_name in config.sports:
        map_configs = _get_ratio_map_configs(sport_name, config)
        for name, map_config in map_configs.items():
            for k in config.ks:
                row = check_ratio_invariance(map_config, k)
                row.update(sport=sport_name, setting=name)
                rows.append(row)
    df = pd.DataFrame(rows)
    return df


def run_random_ratio_checks(config: ExperimentConfig) -> pd.DataFrame:
    """
    Run `check_ratio_invariance()` on random settings and a random `k`.

    The settings are drawn from a fixed seed, in the same order for every
    `n_random`, so a reduced run is the first part of a full run. The maps are
    small (4 x 5 cells, 2,000 samples), since each one only needs some
    landing points near the edge of the reach.

    :param config: how much to run
    :return: one row per pair of maps
    """
    _LOG.debug(hprint.to_str("config"))
    random_check = _CONFIG.notebook_05.random_check
    ranges = _CONFIG.notebook_01
    rng = np.random.default_rng(random_check.rng_seed)
    rows = []
    for _ in tqdm(range(config.n_random), desc="random settings"):
        # The order of the draws decides the settings: keep it.
        sport_name = str(rng.choice(list(_SPORTS)))
        sport = _SPORTS[sport_name]
        court = sport.court
        map_config = dataclasses.replace(
            get_default_map_config(sport_name, n_samples=random_check.n_samples),
            t_r=_CONFIG.notebook_05.ratio_check_t_r_s,
            x1=round(
                float(rng.uniform(-court.width_m / 2, court.width_m / 2)), 1
            ),
            y1=round(float(rng.uniform(ranges.y1_min_m, court.length_m / 2)), 1),
            std_x2=round(
                float(rng.uniform(ranges.std_min_m, ranges.std_max_m)), 1
            ),
            std_y2=round(
                float(rng.uniform(ranges.std_min_m, ranges.std_max_m)), 1
            ),
            v_p=round(
                float(rng.uniform(random_check.v_p_min_mps, V_P_MAX_MPS)), 2
            ),
            ball_speed=round(
                float(rng.uniform(BALL_SPEED_MIN_MPS, sport.max_ball_speed_mps)),
                2,
            ),
            seed=int(rng.integers(ranges.seed_min, ranges.seed_max + 1)),
            n_x=random_check.n_x,
            n_y=random_check.n_y,
        )
        log_k = rng.uniform(
            np.log(random_check.k_min), np.log(random_check.k_max)
        )
        k = round(float(np.exp(log_k)), 4)
        rows.append(check_ratio_invariance(map_config, k))
    df = pd.DataFrame(rows)
    return df


def run_speed_grid(
    config: ExperimentConfig,
) -> Tuple[pd.DataFrame, Dict[int, np.ndarray]]:
    """
    Run the grid of ratios `r` x `v_p` x `t_r`, with the default serve.

    Both `compare_reaction_time()` and `summarize_ratio_collapse()` read this
    grid, so each map is computed once.

    :param config: how much to run
    :return:
        - One row per map, with `run_id`, `sport`, `v_p`, `ball_speed`, `t_r`,
          `r`, and the summary of `_summarize_map()`
        - The `p_winner` of every cell, per `run_id`
    """
    _LOG.debug(hprint.to_str("config"))
    rows = []
    p_winner_maps = {}
    specs = [
        (sport_name, v_p, t_r, r)
        for sport_name in config.sports
        for v_p in _CONFIG.notebook_05.speed_grid_v_p_mps
        for t_r in _CONFIG.notebook_05.speed_grid_t_r_s
        for r in config.r_values
    ]
    for run_id, (sport_name, v_p, t_r, r) in enumerate(
        tqdm(specs, desc="speed grid")
    ):
        # The speeds `v_p` are powers of 2 apart, so `v_p / r` scales exactly.
        map_config = dataclasses.replace(
            _get_base_map_config(sport_name, config),
            v_p=v_p,
            t_r=t_r,
            ball_speed=v_p / r,
        )
        summary, heatmap = compute_run(map_config)
        rows.append(
            {
                "run_id": run_id,
                "sport": sport_name,
                "v_p": v_p,
                "ball_speed": map_config.ball_speed,
                "t_r": t_r,
                "r": r,
                **summary,
            }
        )
        p_winner_maps[run_id] = heatmap["p_winner"].to_numpy()
    grid = pd.DataFrame(rows)
    return grid, p_winner_maps


def summarize_ratio_collapse(
    grid: pd.DataFrame, p_winner_maps: Dict[int, np.ndarray]
) -> pd.DataFrame:
    """
    Measure how far the speed pairs of each ratio are from one curve.

    :param grid: the rows of `run_speed_grid()`
    :param p_winner_maps: the maps of `run_speed_grid()`
    :return: one row per `t_r`, each the largest over the sports and ratios of
        the spread across the speed pairs: `max_p_winner_spread`,
        `mean_p_winner_spread`, `n_region_cells_spread`, and `max_cell_diff`;
        all 0 for `t_r = 0`
    """
    _LOG.debug(hprint.to_str("grid.shape"))
    hdbg.dassert_lte(1, len(grid), "There must be at least 1 map")
    rows = []
    for t_r, runs in grid.groupby("t_r"):
        spreads = runs.groupby(["sport", "r"])[
            ["max_p_winner", "mean_p_winner", "n_region_cells"]
        ].agg(lambda values: values.max() - values.min())
        # The largest cell difference within the speed pairs of one ratio.
        max_cell_diff = 0.0
        for _, pairs in runs.groupby(["sport", "r"]):
            maps = [p_winner_maps[run_id] for run_id in pairs["run_id"]]
            diffs = [np.abs(one_map - maps[0]).max() for one_map in maps]
            max_cell_diff = max(max_cell_diff, float(max(diffs)))
        rows.append(
            {
                "t_r": t_r,
                "max_p_winner_spread": spreads["max_p_winner"].max(),
                "mean_p_winner_spread": spreads["mean_p_winner"].max(),
                "n_region_cells_spread": spreads["n_region_cells"].max(),
                "max_cell_diff": max_cell_diff,
            }
        )
    df = pd.DataFrame(rows)
    return df


def compare_reaction_time(
    grid: pd.DataFrame, p_winner_maps: Dict[int, np.ndarray]
) -> pd.DataFrame:
    """
    Compare each map of the speed grid with its map at `t_r = 0`.

    :param grid: the rows of `run_speed_grid()`, with `t_r = 0` among them
    :param p_winner_maps: the maps of `run_speed_grid()`
    :return: one row per sport, `v_p`, `r`, and `t_r > 0`:
        - `best_t0`, `best_t`, and their difference `d_best`: the highest
          `P(winner)` without and with the reaction time
        - `mean_t0`, `mean_t`, `d_mean`: the same for the mean over the half
        - `region_t0`, `region_t`, `d_region`: the same for the best region
        - `d_centroid_m`: how far the centroid of the best region moves
        - `max_cell_diff`: the largest change of one cell
        - `in_domain`: True if the ball speed is within the widget's range,
          from 5 m/s to the sport's fastest ball
    """
    _LOG.debug(hprint.to_str("grid.shape"))
    hdbg.dassert_in(0.0, set(grid["t_r"]), "The grid must include t_r = 0")
    rows = []
    for (sport, v_p, r), runs in grid.groupby(["sport", "v_p", "r"], sort=False):
        base = runs[runs["t_r"] == 0.0].iloc[0]
        max_ball_speed = _SPORTS[str(sport)].max_ball_speed_mps
        for _, other in runs[runs["t_r"] > 0.0].iterrows():
            cell_diff = (
                p_winner_maps[base["run_id"]] - p_winner_maps[other["run_id"]]
            )
            rows.append(
                {
                    "sport": sport,
                    "v_p": v_p,
                    "r": r,
                    "ball_speed": base["ball_speed"],
                    "t_r": other["t_r"],
                    "reaction_dist_m": v_p * other["t_r"],
                    "best_t0": base["max_p_winner"],
                    "best_t": other["max_p_winner"],
                    "d_best": base["max_p_winner"] - other["max_p_winner"],
                    "mean_t0": base["mean_p_winner"],
                    "mean_t": other["mean_p_winner"],
                    "d_mean": base["mean_p_winner"] - other["mean_p_winner"],
                    "region_t0": base["n_region_cells"],
                    "region_t": other["n_region_cells"],
                    "d_region": base["n_region_cells"] - other["n_region_cells"],
                    "d_centroid_m": float(
                        np.hypot(
                            base["region_centroid_x"]
                            - other["region_centroid_x"],
                            base["region_centroid_y"]
                            - other["region_centroid_y"],
                        )
                    ),
                    "max_cell_diff": float(np.abs(cell_diff).max()),
                    # With a small margin for the rounding of `v_p / r`.
                    "in_domain": v_p / max_ball_speed - 1e-12
                    <= r
                    <= v_p / BALL_SPEED_MIN_MPS + 1e-12,
                }
            )
    df = pd.DataFrame(rows)
    return df


def summarize_reaction_time(comparison: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize `compare_reaction_time()` within the widget's ball speeds.

    :param comparison: the rows of `compare_reaction_time()`
    :return: one row per sport, `v_p`, and `t_r`, with the largest change:
        `best_points` and `mean_points` in percentage points of `P(winner)`,
        `region_cells`, `centroid_m`, and `max_cell_diff`
    """
    _LOG.debug(hprint.to_str("comparison.shape"))
    in_domain = comparison[comparison["in_domain"]]
    hdbg.dassert_lte(1, len(in_domain), "There must be at least 1 row")
    rows = []
    for (sport, v_p, t_r), runs in in_domain.groupby(
        ["sport", "v_p", "t_r"], sort=False
    ):
        rows.append(
            {
                "sport": sport,
                "v_p": v_p,
                "t_r": t_r,
                "best_points": 100 * runs["d_best"].abs().max(),
                "mean_points": 100 * runs["d_mean"].abs().max(),
                "region_cells": runs["d_region"].abs().max(),
                "centroid_m": runs["d_centroid_m"].max(),
                "max_cell_diff": runs["max_cell_diff"].max(),
            }
        )
    df = pd.DataFrame(rows)
    return df


# Categorical slots 1 to 3, with markers and line styles as a second encoding.
_SERIES_STYLE = (
    {"color": "#2a78d6", "marker": "o", "linestyle": "-", "markersize": 8},
    {"color": "#eb6834", "marker": "s", "linestyle": "--", "markersize": 6},
    {"color": "#1baf7a", "marker": "^", "linestyle": ":", "markersize": 5},
)
_METRICS = (
    ("max_p_winner", "highest P(winner)"),
    ("n_region_cells", "best region size (cells)"),
    ("mean_p_winner", "mean P(winner) over the half"),
)


def _style_ratio_axes(ax: Axes, ylabel: str) -> None:
    """
    Style one panel with the ratio `r` on a log scale.

    :param ax: axes to style
    :param ylabel: label of the metric
    """
    ax.set_xscale("log")
    ax.set_xlabel("r = v_p / v_b")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_ratio_collapse(grid: pd.DataFrame, sport_name: str) -> Figure:
    """
    Plot each metric against `r` for the speed pairs with the same `r`.

    At `t_r = 0` the speed pairs fall on one curve; at `t_r = 0.2` s they do
    not.

    :param grid: the rows of `run_speed_grid()`
    :param sport_name: "Tennis" or "Pickleball"
    :return: the figure
    """
    _LOG.debug(hprint.to_str("sport_name"))
    hdbg.dassert_in(sport_name, set(grid["sport"]), "Unknown sport")
    runs = grid[grid["sport"] == sport_name]
    t_rs = (0.0, 0.2)
    fig: Figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for i, t_r in enumerate(t_rs):
        for j, (column, label) in enumerate(_METRICS):
            ax = axes[i, j]
            for style, v_p in zip(
                _SERIES_STYLE, _CONFIG.notebook_05.speed_grid_v_p_mps
            ):
                series = runs[(runs["v_p"] == v_p) & (runs["t_r"] == t_r)]
                series = series.sort_values("r")
                ax.plot(
                    series["r"],
                    series[column],
                    linewidth=2,
                    label=f"v_p = {v_p:g} m/s",
                    **style,
                )
            _style_ratio_axes(ax, label)
            ax.set_title(f"t_r = {t_r:g} s", fontsize=11)
    axes[0, 0].legend(loc="lower left", fontsize=9, frameon=False)
    fig.suptitle(
        f"{sport_name}: 3 speed pairs per ratio r (v_b = v_p / r); at t_r = 0"
        " the 3 curves are one curve",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


def plot_reaction_time(grid: pd.DataFrame, v_p: float) -> Figure:
    """
    Plot each metric against `r` for each reaction time, at one `v_p`.

    :param grid: the rows of `run_speed_grid()`
    :param v_p: the speed of player 1, e.g., 1.5
    :return: the figure
    """
    _LOG.debug(hprint.to_str("v_p"))
    hdbg.dassert_in(v_p, set(grid["v_p"]), "Unknown v_p")
    sports = list(grid["sport"].unique())
    fig: Figure
    fig, axes = plt.subplots(
        len(sports),
        len(_METRICS),
        figsize=(15, 4 * len(sports)),
        sharex=True,
        squeeze=False,
    )
    for i, sport_name in enumerate(sports):
        for j, (column, label) in enumerate(_METRICS):
            ax = axes[i, j]
            for style, t_r in zip(
                _SERIES_STYLE, _CONFIG.notebook_05.speed_grid_t_r_s
            ):
                is_series = (
                    (grid["sport"] == sport_name)
                    & (grid["v_p"] == v_p)
                    & (grid["t_r"] == t_r)
                )
                series = grid[is_series].sort_values("r")
                ax.plot(
                    series["r"],
                    series[column],
                    linewidth=2,
                    label=f"t_r = {t_r:g} s",
                    **style,
                )
            _style_ratio_axes(ax, label)
            ax.set_title(sport_name, fontsize=11)
    axes[0, 0].legend(loc="lower left", fontsize=9, frameon=False)
    fig.suptitle(
        f"Reaction time 0 vs realistic, v_p = {v_p:g} m/s, ball speed"
        " v_b = v_p / r",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


# #############################################################################
# Part 4: Which variables matter
# #############################################################################


def summarize_sensitivity(sweeps: pd.DataFrame) -> pd.DataFrame:
    """
    Measure how much each swept setting moves the results.

    :param sweeps: the rows of `run_all_sweeps()`
    :return: one row per experiment, sport, and setting, with the lowest and
        the highest `P(winner)` over the sweep (`best_low`, `best_high`) and
        `best_range_points` in percentage points, and the same for the mean
        over the half (`mean_low`, `mean_high`, `mean_range_points`); within
        an experiment and a sport, the setting that moves the highest
        `P(winner)` most comes first
    """
    _LOG.debug(hprint.to_str("sweeps.shape"))
    hdbg.dassert_lte(1, len(sweeps), "There must be at least 1 run")
    rows = []
    for (experiment, sport, var), runs in sweeps.groupby(
        ["experiment", "sport", "sweep_var"], sort=False
    ):
        best = runs["max_p_winner"]
        mean = runs["mean_p_winner"]
        rows.append(
            {
                "experiment": experiment,
                "sport": sport,
                "setting": var,
                "best_low": best.min(),
                "best_high": best.max(),
                "best_range_points": 100 * (best.max() - best.min()),
                "mean_low": mean.min(),
                "mean_high": mean.max(),
                "mean_range_points": 100 * (mean.max() - mean.min()),
            }
        )
    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["experiment", "sport", "best_range_points"],
        ascending=[True, True, False],
        kind="stable",
    ).reset_index(drop=True)
    return df


def format_ties_at_0(
    table: pd.DataFrame, column: str, *, decimals: int = 3
) -> pd.DataFrame:
    """
    Round a table to show it, and write `TIE_AT_0` where a value is 0.

    :param table: the table, e.g., from `summarize_sensitivity()`
    :param column: a column with a highest `P(winner)`, e.g., "best_low"
    :param decimals: number of decimals
    :return: the rounded table; `column` stays a number if it has no 0
    """
    _LOG.debug(hprint.to_str("table.shape column decimals"))
    hdbg.dassert_in(column, table.columns, "Unknown column")
    rounded = table.round(decimals)
    # Before the rounding, since a small value is not a tie.
    is_tie = table[column] == 0
    if is_tie.any():
        rounded[column] = rounded[column].astype(object).mask(is_tie, TIE_AT_0)
    return rounded


# The `figures` directory of the paper, from this file.
PAPER_FIGURES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "papers",
    "Optimal_strategy_for_racket_sports",
    "figures",
)
# The model of the figures of the paper.
_PAPER_MODEL = "pong"
# Environment variable with the directory for the figure data of another model.
_OUTPUT_DIR_ENV_VAR = "RACKET_OUTPUT_DIR"


def get_figure_data_dir() -> str:
    """
    Get where the full runs save the data of the figures.

    Only the model of the paper writes in the directory of the paper. Call it
    before a long run, since it fails if there is nowhere to write.

    :return: `PAPER_FIGURES_DIR` for the model of the paper, and the directory of
        the environment variable `RACKET_OUTPUT_DIR` for any other one
    """
    out_dir = PAPER_FIGURES_DIR
    model = _CONFIG.get_model().name
    if model != _PAPER_MODEL:
        out_dir = os.environ.get(_OUTPUT_DIR_ENV_VAR, "")
        hdbg.dassert_ne(
            out_dir,
            "",
            "The model '%s' is not the one of the paper: set %s to save its data",
            model,
            _OUTPUT_DIR_ENV_VAR,
        )
        hdbg.dassert_ne(
            os.path.realpath(out_dir),
            os.path.realpath(PAPER_FIGURES_DIR),
            "Only the model of the paper can write its data",
        )
    hdbg.dassert_dir_exists(out_dir)
    _LOG.debug("return=%s", out_dir)
    return out_dir


def save_paper_figure_data(
    sweeps: pd.DataFrame,
    serve_map: pd.DataFrame,
    middle_loss: pd.DataFrame,
    error_sweep: pd.DataFrame,
    out_dir: str,
) -> Dict[str, str]:
    """
    Save the data of the paper's figures, for `figures/make_figures.py`.

    The serve map is saved only outside `PAPER_FIGURES_DIR`, since the one there
    is from `serve_landing`, and only the older `paper.md` uses it.

    :param sweeps: the rows of `run_all_sweeps()`
    :param serve_map: the rows of `run_serve_map()`
    :param middle_loss: the rows of `summarize_middle_loss()`
    :param error_sweep: the rows of `summarize_error_sweep()`
    :param out_dir: where to save the files, e.g., from `get_figure_data_dir()`
    :return: the path of each file, per name
    """
    _LOG.debug(hprint.to_str("out_dir"))
    hdbg.dassert_dir_exists(out_dir)
    # The sweeps around the defaults: each row is one value of one setting.
    runs = sweeps[sweeps["experiment"] == "sweep_defaults"]
    rows = [
        (
            row["sport"],
            row["sweep_var"],
            row[row["sweep_var"]],
            row["max_p_winner"],
        )
        for _, row in runs.iterrows()
    ]
    sweep_df = pd.DataFrame(
        rows, columns=["sport", "setting", "value", "max_p_winner"]
    )
    # The main table of the middle: the whole half, with the most samples.
    is_main = (
        (middle_loss["n_samples"] == middle_loss["n_samples"].max())
        & (middle_loss["seed"] == middle_loss["seed"].min())
        & (middle_loss["min_depth_m"] == 0.0)
    )
    columns = ["sport", "v_p", "loss_points_low", "loss_points_high"]
    middle_df = middle_loss.loc[is_main, columns]
    # The loss of the middle and the best target, for each factor of the error.
    columns = ["sport", "min_depth_m", "factor"] + [
        f"{column}_{name}"
        for column in ("loss_points", "off_center_m", "depth_m")
        for name in ("low", "median", "high")
    ]
    error_df = error_sweep[columns]
    dfs = {
        "sweeps": sweep_df,
        # The rounding removes only the last bits, e.g., 0.010000000000010001.
        "middle_loss": middle_df.round(6),
        "error_sweep": error_df.round(6),
    }
    if os.path.realpath(out_dir) != os.path.realpath(PAPER_FIGURES_DIR):
        # The serve map where the serve matters.
        corner = serve_map[serve_map["group"] == "fast_p1_slow_ball"]
        dfs["serve_depth"] = corner[["sport", "x1", "y1", "max_p_winner"]]
    paths = {}
    for name, df in dfs.items():
        paths[name] = os.path.join(out_dir, f"variable_sensitivity_{name}.csv")
        df.to_csv(paths[name], index=False)
    return paths
