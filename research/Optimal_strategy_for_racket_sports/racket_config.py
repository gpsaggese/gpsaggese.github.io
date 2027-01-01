"""
Parameters of the racket sports models and of the notebooks, from one file.

- `racket_config.yaml` has the values, with their units and sources
- The frozen dataclasses below say which parameters exist, their types, and
  which values make sense
- `racket_config_loader.py` reads the file; only `load_racket_config()` calls it
- The rest of the code gets the parameters from `get_racket_config()`
- `RacketConfig.get_model()` is the model that runs: the one of the file, or the
  one that the environment variable `RACKET_MODEL` names

Import as:

import research.Optimal_strategy_for_racket_sports.racket_config as rosfrsrco
"""

import dataclasses
import functools
import logging
import os
from typing import Any, Optional, Sequence, Tuple

import helpers.hdbg as hdbg
import helpers.hprint as hprint

from research.Optimal_strategy_for_racket_sports import racket_config_loader

_LOG = logging.getLogger(__name__)

# A section `reduced` of the file lists only what differs from `full`; what it
# lists replaces the whole value of `full`.
_REDUCED = {racket_config_loader.OVERRIDE_OF: "full"}

# Parts of the name of a serve, e.g., "body-mid": across and along the court.
_SERVE_X_NAMES = ("wide", "body", "T")
_SERVE_Y_NAMES = ("short", "mid", "deep")
SERVE_NAMES = tuple(f"{x}-{y}" for x in _SERVE_X_NAMES for y in _SERVE_Y_NAMES)
_SIDES = ("deuce", "ad")
# Shapes of the spread as a function of the ball speed, for notebook 07.
SPREAD_SHAPES = ("linear", "knee", "parabola", "one_sided_parabola")

# Where player 2 hits the return: on the line of the serve at `contact_y_m` of the
# sport, or where the serve lands.
HIT_AT_CONTACT_Y = "contact_y"
HIT_AT_SERVE_LANDING = "serve_landing"

# Environment variable with the name of the model that runs, instead of the one
# of the file.
MODEL_ENV_VAR = "RACKET_MODEL"

# Settings of the speed scaling check of notebook 05 whose serve is
# `ratio_check_serve_x_m` and `ratio_check_serve_y_m` of the sport.
WIDE_SHORT_SETTINGS = "wide_short_slow"


# #############################################################################
# Checks
# #############################################################################


def _dassert_positive(config: Any, *names: str) -> None:
    """
    Check that fields are positive.

    :param config: dataclass with the fields
    :param names: names of the fields
    """
    for name in names:
        hdbg.dassert_lt(0, getattr(config, name), "%s must be positive", name)


def _dassert_non_negative(config: Any, *names: str) -> None:
    """
    Check that fields are not negative.

    :param config: dataclass with the fields
    :param names: names of the fields
    """
    for name in names:
        hdbg.dassert_lte(
            0, getattr(config, name), "%s must not be negative", name
        )


def _dassert_increasing(config: Any, *names: str) -> None:
    """
    Check that fields have at least 1 value, each larger than the one before.

    :param config: dataclass with the fields
    :param names: names of the fields
    """
    for name in names:
        values = getattr(config, name)
        hdbg.dassert_lte(1, len(values), "%s must not be empty", name)
        hdbg.dassert_eq(
            list(values), sorted(set(values)), "%s must increase", name
        )


def _dassert_known(
    names: Sequence[str], known: Sequence[str], what: str
) -> None:
    """
    Check that names exist and that none is repeated.

    :param names: names to check
    :param known: names that exist
    :param what: what the names are, for the error message, e.g., "sports"
    """
    hdbg.dassert_eq(len(names), len(set(names)), "Repeated %s", what)
    hdbg.dassert_is_subset(names, known, "Unknown %s", what)


def _dassert_has_default(config: Any, name: str, default: float) -> None:
    """
    Check that a sweep has the default value among its values.

    :param config: dataclass with the sweep
    :param name: name of the field with the sweep
    :param default: the default value
    """
    hdbg.dassert_in(
        default, getattr(config, name), "%s must have the default value", name
    )


# #############################################################################
# SportConfig
# #############################################################################


@dataclasses.dataclass(frozen=True)
class CourtConfig:
    """
    Size of the court and of the net.
    """

    length_m: float
    width_m: float
    # Distances from the net.
    service_line_m: float
    non_volley_zone_m: float
    net_height_center_m: float
    net_height_post_m: float

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_positive(
            self,
            "length_m",
            "width_m",
            "service_line_m",
            "net_height_center_m",
            "net_height_post_m",
        )
        _dassert_non_negative(self, "non_volley_zone_m")
        hdbg.dassert_lt(self.non_volley_zone_m, self.service_line_m)


@dataclasses.dataclass(frozen=True)
class ServeConfig:
    """
    Where the named serves land in the deuce box; the ad side is the mirror.
    """

    x_wide_m: float
    x_body_m: float
    x_t_m: float
    y_short_m: float
    y_mid_m: float
    y_deep_m: float

    def __post_init__(self) -> None:
        """
        Validate the values: the deuce box is at `x < 0` and `y > 0`.
        """
        hdbg.dassert_lt(self.x_wide_m, self.x_body_m)
        hdbg.dassert_lt(self.x_body_m, self.x_t_m)
        hdbg.dassert_lt(self.x_t_m, 0)
        hdbg.dassert_lt(0, self.y_short_m)
        hdbg.dassert_lt(self.y_short_m, self.y_mid_m)
        hdbg.dassert_lt(self.y_mid_m, self.y_deep_m)

    def get_xy(self, serve_name: str, side: str) -> Tuple[float, float]:
        """
        Get where a named serve lands.

        :param serve_name: name of the serve, e.g., "body-mid"
        :param side: "deuce" or "ad"
        :return: `(x1, y1)`, e.g., `(-2.1, 3.2)` in tennis from the deuce side
        """
        _LOG.debug(hprint.to_str("serve_name side"))
        # Any other side would be read as the ad side, and mirror the serve.
        hdbg.dassert_in(side, _SIDES, "Unknown side")
        x_values = {
            "wide": self.x_wide_m,
            "body": self.x_body_m,
            "T": self.x_t_m,
        }
        y_values = {
            "short": self.y_short_m,
            "mid": self.y_mid_m,
            "deep": self.y_deep_m,
        }
        hdbg.dassert_in(serve_name, SERVE_NAMES, "Unknown serve")
        x_name, y_name = serve_name.split("-")
        sign = 1.0 if side == "deuce" else -1.0
        # Adding 0.0 avoids a -0.0 in the settings string.
        serve_xy = (sign * x_values[x_name] + 0.0, y_values[y_name])
        return serve_xy


@dataclasses.dataclass(frozen=True)
class SportConfig:
    """
    Everything that depends on the sport.
    """

    name: str
    court: CourtConfig
    max_ball_speed_mps: float
    # Default ball speed of the return.
    ball_speed_mps: float
    # Height of the ball at the serve, for the trajectory model.
    serve_contact_height_m: float
    # Distance from the net where player 2 hits the return, unless the model
    # hits from where the serve lands.
    contact_y_m: float
    # Vertical speed after the bounce over the one before, `e`.
    bounce_restitution: float
    serve: ServeConfig
    # Cells of the `P(winner)` map, across and along player 1's half.
    grid_n_x: int
    grid_n_y: int
    # Size of the cells of the environment of notebook 06.
    rl_grid_step_m: float
    # Ball speeds of the sweeps of notebook 05.
    sweep_ball_speed_mps: Tuple[float, ...]
    # Wide and short serve of the speed scaling check of notebook 05.
    ratio_check_serve_x_m: float
    ratio_check_serve_y_m: float

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_positive(
            self,
            "max_ball_speed_mps",
            "ball_speed_mps",
            "serve_contact_height_m",
            "grid_n_x",
            "grid_n_y",
            "rl_grid_step_m",
            "bounce_restitution",
        )
        hdbg.dassert_lte(
            self.bounce_restitution, 1, "The bounce does not add speed"
        )
        hdbg.dassert_lt(
            self.court.length_m / 2,
            self.contact_y_m,
            "`contact_y_m` must be behind the baseline",
        )
        _dassert_increasing(self, "sweep_ball_speed_mps")
        hdbg.dassert_eq(
            self.sweep_ball_speed_mps[-1],
            self.max_ball_speed_mps,
            "The last ball speed of the sweep must be `max_ball_speed_mps`",
        )
        _dassert_has_default(self, "sweep_ball_speed_mps", self.ball_speed_mps)
        # Same rule as `ReturnEnv` of notebook 06: the whole number of cells
        # closest to each side of player 1's half over the step.
        n_cells = (
            round(self.court.width_m / self.rl_grid_step_m),
            round(self.court.length_m / 2 / self.rl_grid_step_m),
        )
        hdbg.dassert_eq(
            n_cells,
            (self.grid_n_x, self.grid_n_y),
            "`rl_grid_step_m` must give `grid_n_x` by `grid_n_y` cells",
        )


# #############################################################################
# Model
# #############################################################################


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    """
    Named model of the return of serve.
    """

    name: str
    # Speed of player 1 after the reaction.
    move_speed_mps: float
    # `HIT_AT_CONTACT_Y` or `HIT_AT_SERVE_LANDING`.
    player2_hits_at: str
    # Whether player 1 can also meet the ball after its bounce.
    second_bounce: bool

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_positive(self, "move_speed_mps")
        hdbg.dassert_in(
            self.player2_hits_at,
            (HIT_AT_CONTACT_Y, HIT_AT_SERVE_LANDING),
            "Unknown `player2_hits_at`",
        )


@dataclasses.dataclass(frozen=True)
class BounceConfig:
    """
    The return after its bounce, the same for every sport.
    """

    # Peak height of the return over the net height at the center.
    peak_height_net_ratio: float
    # Horizontal speed after the bounce over the one before, `c`.
    speed_ratio: float

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_positive(self, "peak_height_net_ratio", "speed_ratio")
        hdbg.dassert_lte(self.speed_ratio, 1, "The bounce does not add speed")


@dataclasses.dataclass(frozen=True)
class PlayerConfig:
    """
    How fast player 1 reacts, and at which height a player hits the ball.
    """

    reaction_time_s: float
    contact_height_m: float

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_non_negative(self, "reaction_time_s")
        _dassert_positive(self, "contact_height_m")


@dataclasses.dataclass(frozen=True)
class ShotErrorConfig:
    """
    Errors of a shot in the trajectory model of notebooks 02 to 04.
    """

    sigma_theta_deg: float
    sigma_v_frac: float
    sigma_phi_deg: float

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_non_negative(
            self, "sigma_theta_deg", "sigma_v_frac", "sigma_phi_deg"
        )


@dataclasses.dataclass(frozen=True)
class MapDefaultsConfig:
    """
    Defaults of the `P(winner)` map that are the same for every sport.
    """

    side: str
    serve_name: str
    std_x2_m: float
    std_y2_m: float
    seed: int
    n_samples: int
    # A target is in the best region if it is within this many standard errors
    # of the highest `P(winner)`.
    best_region_n_se: float

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        hdbg.dassert_in(self.side, _SIDES)
        _dassert_positive(
            self, "std_x2_m", "std_y2_m", "n_samples", "best_region_n_se"
        )
        _dassert_non_negative(self, "seed")


# #############################################################################
# Notebook 01
# #############################################################################


@dataclasses.dataclass(frozen=True)
class WidgetConfig:
    """
    Ranges of the controls of notebook 01, and what only its Cell 1.1 uses.
    """

    # Ranges of the model, which notebook 05 also uses. The highest ball speed
    # is the one of the sport.
    ball_speed_min_mps: float
    v_p_min_mps: float
    v_p_max_mps: float
    t_r_min_s: float
    t_r_max_s: float
    std_min_m: float
    std_max_m: float
    seed_min: int
    seed_max: int
    y1_min_m: float
    # How far outside the lines the target can be.
    target_margin_m: float
    # Cell 1.1: samples, and where the target starts.
    shot_n_samples: int
    shot_target_x_frac: float
    shot_target_inset_m: float
    # Where the server is drawn: from the center line, and behind the baseline.
    server_x_m: float
    server_behind_m: float

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_positive(
            self,
            "ball_speed_min_mps",
            "std_min_m",
            "y1_min_m",
            "shot_n_samples",
            "shot_target_x_frac",
        )
        _dassert_non_negative(
            self,
            "v_p_min_mps",
            "t_r_min_s",
            "seed_min",
            "target_margin_m",
            "shot_target_inset_m",
            "server_x_m",
            "server_behind_m",
        )
        hdbg.dassert_lt(self.v_p_min_mps, self.v_p_max_mps)
        hdbg.dassert_lt(self.t_r_min_s, self.t_r_max_s)
        hdbg.dassert_lt(self.std_min_m, self.std_max_m)
        hdbg.dassert_lt(self.seed_min, self.seed_max)


# #############################################################################
# Notebook 05
# #############################################################################


@dataclasses.dataclass(frozen=True)
class SettingsConfig:
    """
    Named settings of a map: only what differs from the defaults.
    """

    name: str
    serve_name: Optional[str] = None
    v_p_mps: Optional[float] = None
    ball_speed_mps: Optional[float] = None
    std_x2_m: Optional[float] = None
    std_y2_m: Optional[float] = None
    seed: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class RandomCheckConfig:
    """
    Random settings of the speed scaling check.

    The ranges that are not here are those of `WidgetConfig`.
    """

    # Seed of the generator that draws the settings.
    rng_seed: int
    n_samples: int
    n_x: int
    n_y: int
    # Unlike the widget, player 1 always moves.
    v_p_min_mps: float
    # Range of the factor of the two speeds.
    k_min: float
    k_max: float

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_non_negative(self, "rng_seed")
        _dassert_positive(
            self, "n_samples", "n_x", "n_y", "v_p_min_mps", "k_min"
        )
        hdbg.dassert_lt(self.k_min, self.k_max)


@dataclasses.dataclass(frozen=True)
class MiddleLossConfig:
    """
    What the middle of the half loses against the best target.
    """

    v_p_mps: Tuple[float, ...]
    # Smallest distance of the targets from the net.
    min_depth_m: Tuple[float, ...]
    # The last number of samples and the first seed give the main tables.
    n_samples: Tuple[int, ...]
    seeds: Tuple[int, ...]

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_increasing(self, "v_p_mps", "min_depth_m", "n_samples", "seeds")
        hdbg.dassert_lt(0, self.n_samples[0], "Not enough samples")
        hdbg.dassert_eq(
            self.min_depth_m[0], 0.0, "The first depth must keep the whole half"
        )


@dataclasses.dataclass(frozen=True)
class SensitivityRunConfig:
    """
    How much of notebook 05 to run.
    """

    sports: Tuple[str, ...]
    n_samples: int
    # Sides and named serves of the corners.
    sides: Tuple[str, ...]
    serve_names: Tuple[str, ...]
    # Keep every `*_step`-th value of a sweep, and point of the serve grid.
    sweep_step: int
    serve_map_step: int
    serve_map_names: Tuple[str, ...]
    # Factors and random settings of the speed scaling check.
    ks: Tuple[float, ...]
    n_random: int
    # Ratios `v_p / v_b` of the speed grid.
    r_values: Tuple[float, ...]
    # Error sweep: factors of both spreads, samples per target, seeds, and smallest
    # distance of the targets from the net.
    error_factors: Tuple[float, ...]
    error_n_samples: int
    error_seeds: Tuple[int, ...]
    error_min_depth_m: Tuple[float, ...]

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_positive(
            self,
            "n_samples",
            "sweep_step",
            "serve_map_step",
            "error_n_samples",
        )
        _dassert_non_negative(self, "n_random")
        _dassert_known(self.sides, _SIDES, "sides")
        _dassert_increasing(
            self,
            "ks",
            "r_values",
            "error_factors",
            "error_seeds",
            "error_min_depth_m",
        )
        hdbg.dassert_lt(0, self.error_factors[0], "A factor must be positive")
        hdbg.dassert_in(
            1.0, self.error_factors, "The factors must have the defaults"
        )
        hdbg.dassert_eq(
            self.error_min_depth_m[0],
            0.0,
            "The first depth must keep the whole half",
        )


@dataclasses.dataclass(frozen=True)
class SensitivityConfig:
    """
    Notebook 05: how `P(winner)` depends on each variable.
    """

    # Sweeps; the ball speeds depend on the sport.
    sweep_v_p_mps: Tuple[float, ...]
    sweep_t_r_s: Tuple[float, ...]
    sweep_std_m: Tuple[float, ...]
    # Grid of serves: its step, and its distance from the near edge of the box.
    serve_map_step_m: float
    serve_map_margin_m: float
    serve_map_settings: Tuple[SettingsConfig, ...]
    # Speed scaling check.
    ratio_check_t_r_s: float
    ratio_check_settings: Tuple[SettingsConfig, ...]
    random_check: RandomCheckConfig
    # Speed grid, next to the ratios of the run.
    speed_grid_v_p_mps: Tuple[float, ...]
    speed_grid_t_r_s: Tuple[float, ...]
    middle_loss: MiddleLossConfig
    full: SensitivityRunConfig
    reduced: SensitivityRunConfig = dataclasses.field(metadata=_REDUCED)

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_increasing(
            self,
            "sweep_v_p_mps",
            "sweep_t_r_s",
            "sweep_std_m",
            "speed_grid_v_p_mps",
            "speed_grid_t_r_s",
        )
        _dassert_positive(self, "serve_map_step_m")
        _dassert_non_negative(self, "serve_map_margin_m", "ratio_check_t_r_s")
        known = [settings.name for settings in self.serve_map_settings]
        for run in (self.full, self.reduced):
            _dassert_known(run.serve_map_names, known, "serve maps")
        # Without this name, its own serve would be ignored.
        ratio_names = [settings.name for settings in self.ratio_check_settings]
        hdbg.dassert_in(WIDE_SHORT_SETTINGS, ratio_names)


# #############################################################################
# Notebook 06
# #############################################################################


@dataclasses.dataclass(frozen=True)
class RlRunConfig:
    """
    How much of notebook 06 to run.
    """

    # Serves per side of a grid over the deuce box: 1 is the middle serve.
    n_serves_per_side: int
    # Points per target of the brute force, and its first reset seed.
    n_samples: int
    env_seed: int
    # Samples per target of the Monte Carlo map, and its seed.
    m2_n_samples: int
    m2_seed: int
    # PPO steps per run, and one run per seed.
    total_timesteps: int
    seeds: Tuple[int, ...]

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_positive(
            self,
            "n_serves_per_side",
            "n_samples",
            "m2_n_samples",
            "total_timesteps",
        )
        _dassert_non_negative(self, "env_seed", "m2_seed")
        _dassert_increasing(self, "seeds")


@dataclasses.dataclass(frozen=True)
class RlConfig:
    """
    Notebook 06: the return as a Gymnasium environment, solved with PPO.
    """

    # Arguments of `stable_baselines3.PPO()`.
    policy: str
    device: str
    # Points of `P(winner)` a run can lose and still pass with a tolerance.
    tolerance_points: float
    full: RlRunConfig
    reduced: RlRunConfig = dataclasses.field(metadata=_REDUCED)

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_non_negative(self, "tolerance_points")


# #############################################################################
# Notebook 07
# #############################################################################


@dataclasses.dataclass(frozen=True)
class VariantConfig:
    """
    Variant of the speed sweeps: only what differs from the base.
    """

    name: str
    shape: Optional[str] = None
    # `a_x / a`: how much the width depends on the ball speed.
    a_x_frac: Optional[float] = None
    # Spread at the default ball speed.
    std0_x_m: Optional[float] = None
    std0_y_m: Optional[float] = None
    v_p_mps: Optional[float] = None
    serve_name: Optional[str] = None
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        if self.shape is not None:
            hdbg.dassert_in(self.shape, SPREAD_SHAPES)


@dataclasses.dataclass(frozen=True)
class VariantRunConfig:
    """
    Values of the coefficient `a` that a run uses for one variant.
    """

    name: str
    a_values: Tuple[float, ...]

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_increasing(self, "a_values")
        hdbg.dassert_lte(0, self.a_values[0], "a must not be negative")


@dataclasses.dataclass(frozen=True)
class SpeedRunConfig:
    """
    How much of the speed sweeps of notebook 07 to run.
    """

    sports: Tuple[str, ...]
    n_samples: int
    # Ball speeds over the default ball speed.
    speed_ratios: Tuple[float, ...]
    # A variant that is not listed is not run.
    variants: Tuple[VariantRunConfig, ...]
    # Values of `a` of the speed scaling check; none to skip it.
    scaling_a_values: Tuple[float, ...]

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_positive(self, "n_samples")
        _dassert_increasing(self, "speed_ratios")
        hdbg.dassert_lt(0, self.speed_ratios[0])


@dataclasses.dataclass(frozen=True)
class ThresholdRunConfig:
    """
    How much of the threshold run of notebook 07 to run.
    """

    sweeps: SpeedRunConfig
    # Seeds of the extra runs, besides the default one.
    extra_seeds: Tuple[int, ...]

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        _dassert_increasing(self, "extra_seeds")


@dataclasses.dataclass(frozen=True)
class ThresholdConfig:
    """
    Threshold of `a` in notebook 07.
    """

    # Sport and variants whose maps run again with other seeds.
    seed_sport: str
    seed_variants: Tuple[str, ...]
    full: ThresholdRunConfig
    reduced: ThresholdRunConfig = dataclasses.field(metadata=_REDUCED)


@dataclasses.dataclass(frozen=True)
class SpeedConfig:
    """
    Notebook 07: the spread grows with the ball speed.
    """

    # The base: the other settings are the defaults of the map.
    base_shape: str
    base_a_x_frac: float
    variants: Tuple[VariantConfig, ...]
    # The variants of the paper's figure.
    figure_variants: Tuple[str, ...]
    # Speed scaling check.
    scaling_k: float
    scaling_speed_ratio: float
    scaling_t_r_s: float
    full: SpeedRunConfig
    reduced: SpeedRunConfig = dataclasses.field(metadata=_REDUCED)
    threshold: ThresholdConfig

    def __post_init__(self) -> None:
        """
        Validate the values.
        """
        hdbg.dassert_in(self.base_shape, SPREAD_SHAPES)
        _dassert_non_negative(self, "base_a_x_frac", "scaling_t_r_s")
        _dassert_positive(self, "scaling_k", "scaling_speed_ratio")
        known = [variant.name for variant in self.variants]
        _dassert_known(self.figure_variants, known, "variants")
        _dassert_known(self.threshold.seed_variants, known, "variants")
        for run in self.get_runs():
            names = [variant.name for variant in run.variants]
            _dassert_known(names, known, "variants")

    def get_runs(self) -> Tuple[SpeedRunConfig, ...]:
        """
        Get the 4 runs of sweeps.

        :return: the full and the reduced run, then those of the threshold
        """
        runs = (
            self.full,
            self.reduced,
            self.threshold.full.sweeps,
            self.threshold.reduced.sweeps,
        )
        return runs


# #############################################################################
# RacketConfig
# #############################################################################


@dataclasses.dataclass(frozen=True)
class RacketConfig:
    """
    All the parameters.
    """

    # Name of the model that runs.
    model: str
    models: Tuple[ModelConfig, ...]
    bounce: BounceConfig
    gravity_mps2: float
    sports: Tuple[SportConfig, ...]
    player: PlayerConfig
    shot_error: ShotErrorConfig
    map_defaults: MapDefaultsConfig
    notebook_01: WidgetConfig
    notebook_05: SensitivityConfig
    notebook_06: RlConfig
    notebook_07: SpeedConfig

    def __post_init__(self) -> None:
        """
        Validate what one section uses and another one defines.
        """
        _dassert_positive(self, "gravity_mps2")
        # Also checks that the model exists.
        self.get_model()
        sports = [sport.name for sport in self.sports]
        threshold = self.notebook_07.threshold
        hdbg.dassert_in(threshold.seed_sport, sports)
        runs_05 = (self.notebook_05.full, self.notebook_05.reduced)
        for run in runs_05 + self.notebook_07.get_runs():
            _dassert_known(run.sports, sports, "sports")
        for run_05 in runs_05:
            _dassert_known(run_05.serve_names, SERVE_NAMES, "serves")
        settings = (
            (self.map_defaults,)
            + self.notebook_05.serve_map_settings
            + self.notebook_05.ratio_check_settings
            + self.notebook_07.variants
        )
        for one_settings in settings:
            if one_settings.serve_name is not None:
                hdbg.dassert_in(one_settings.serve_name, SERVE_NAMES)
        for sport in self.sports:
            hdbg.dassert_eq(
                sport.sweep_ball_speed_mps[0],
                self.notebook_01.ball_speed_min_mps,
                "The first ball speed of the sweep must be `ball_speed_min_mps`",
            )
        defaults = self.map_defaults
        sweeps = self.notebook_05
        for model in self.models:
            _dassert_has_default(sweeps, "sweep_v_p_mps", model.move_speed_mps)
            _dassert_has_default(
                sweeps.middle_loss, "v_p_mps", model.move_speed_mps
            )
        _dassert_has_default(sweeps, "sweep_t_r_s", self.player.reaction_time_s)
        _dassert_has_default(sweeps, "sweep_std_m", defaults.std_x2_m)
        _dassert_has_default(sweeps, "sweep_std_m", defaults.std_y2_m)

    def get_model(self, name: str = "") -> ModelConfig:
        """
        Get a model of the return.

        :param name: name of the model, e.g., "serve_landing"; empty for the one
            that runs
        :return: the model
        """
        _LOG.debug(hprint.to_str("name"))
        models = {model.name: model for model in self.models}
        name = name or self.model
        hdbg.dassert_in(name, models, "Unknown model")
        return models[name]

    def get_sport(self, name: str) -> SportConfig:
        """
        Get the parameters of a sport.

        :param name: "Tennis" or "Pickleball"
        :return: the parameters
        """
        _LOG.debug(hprint.to_str("name"))
        sports = {sport.name: sport for sport in self.sports}
        hdbg.dassert_in(name, sports, "Unknown sport")
        return sports[name]


def load_racket_config(*, file_name: str = "") -> RacketConfig:
    """
    Read the parameters, and check all of them.

    :param file_name: path of the YAML file; empty for `racket_config.yaml`
        next to this module
    :return: the parameters
    """
    _LOG.debug(hprint.to_str("file_name"))
    if not file_name:
        dir_name = os.path.dirname(os.path.abspath(__file__))
        file_name = os.path.join(dir_name, "racket_config.yaml")
    config: RacketConfig = racket_config_loader.load_config(
        file_name, RacketConfig
    )
    return config


@functools.lru_cache(maxsize=None)
def get_racket_config() -> RacketConfig:
    """
    Get the parameters of `racket_config.yaml`, for the model that runs.

    The file and `RACKET_MODEL` are read once per process, so restart the kernel
    of a notebook after a change of either.

    :return: the parameters
    """
    config = load_racket_config()
    model = os.environ.get(MODEL_ENV_VAR, "")
    if model:
        config = dataclasses.replace(config, model=model)
    _LOG.debug("The model that runs is '%s'", config.model)
    return config
