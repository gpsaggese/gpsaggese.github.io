"""
Generate the paper figures that come from the code of the project.

- `winner_heatmaps.png` (Section IV-H): the `P(winner)` maps of tennis and
  pickleball at the defaults of Cell 2.1 of notebook 01, computed and drawn with
  the functions of its utils
- `rl_env_vs_m2_pickleball.png` (Section VIII-E): the brute force map through
  the env and the Monte Carlo map of Section IV-H for the middle pickleball
  serve, computed with the functions of the notebook 06
  utils, with the seeds and the samples of its full run, which reproduce the
  maps saved in the notebook; it takes seconds, since it trains no agent

Both figures are those of the model of `paper.tex`, `pong` of
`racket_config.yaml`, whatever model runs by default (#1251). The older
`paper.md` still uses `winner_heatmap_tennis.png`, of the model `serve_landing`,
which this script no longer draws.

Run from the root of the repo, in the container of the project, with
`gymnasium` installed:
> PYTHONPATH=.:helpers_root python3 \
    papers/Optimal_strategy_for_racket_sports/figures/make_code_figures.py
"""

import logging
import os
from typing import List

import matplotlib.collections as mcollections
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import helpers.hdbg as hdbg

import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_01_shot_probability_utils as rosfrsnrs0spu
import research.Optimal_strategy_for_racket_sports.notebooks.racket_sports_06_rl_return_utils as rosfrsnrs0rru
from research.Optimal_strategy_for_racket_sports import (
    racket_config,
    racket_params,
)

_LOG = logging.getLogger(__name__)

# #############################################################################
# Constants
# #############################################################################


# Directory of the paper figures, from the root of the repo.
_FIGURES_DIR = "papers/Optimal_strategy_for_racket_sports/figures"

# Name of `P(winner)` in the paper.
_P_WIN_LABEL = r"$P_{\mathrm{win}}$"

# The model of the paper: player 1 at 3 m/s, and player 2 hits from behind the
# baseline, on the line of the serve.
_PAPER_MODEL = racket_config.get_racket_config().get_model("pong")


# #############################################################################
# Helpers
# #############################################################################


def _add_shared_legend(
    fig: Figure, ax: Axes, *, has_returner: bool = False
) -> None:
    """
    Replace the legends of the maps with one legend below the figure.

    The labels drop the numbers of each map (the size of the region, the
    `P(winner)` of the best target), which the caption gives, and use the names
    of the players in the paper.

    :param fig: figure of the maps
    :param ax: one of the maps, drawn by `plot_winner_heatmap()`
    :param has_returner: whether the maps show the half of the returner
    """
    labels_by_prefix = {
        "best region": "best region: within 2 standard errors of the highest",
        "best target": "best target: cell of the region closest to its center",
        "player 1": "server",
    }
    if has_returner:
        labels_by_prefix["player 2"] = "returner, at the contact point"
    handles, labels = [], []
    for handle, label in zip(*ax.get_legend_handles_labels()):
        for prefix, new_label in labels_by_prefix.items():
            if label.startswith(prefix):
                handles.append(handle)
                labels.append(new_label)
    hdbg.dassert_eq(
        len(handles), len(labels_by_prefix), "Expected one handle per label"
    )
    for map_ax in fig.axes:
        legend = map_ax.get_legend()
        if legend is not None:
            legend.remove()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.45, -0.08),
        ncol=2,
        fontsize=8,
    )


def _shrink_star(ax: Axes) -> None:
    """
    Make the star of the best target smaller, so that it does not hide a region
    of a single cell.

    :param ax: axes drawn by `plot_winner_heatmap()`
    """
    stars = [line for line in ax.lines if line.get_marker() == "*"]
    hdbg.dassert_eq(len(stars), 1, "Expected 1 star on the axes")
    stars[0].set_markersize(9)


def _remove_colorbar(ax: Axes) -> mcollections.QuadMesh:
    """
    Remove the colorbar that `plot_winner_heatmap()` adds next to a map.

    :param ax: axes drawn by `plot_winner_heatmap()`
    :return: the mesh of the map, to draw a shared colorbar
    """
    meshes: List[mcollections.QuadMesh] = [
        collection
        for collection in ax.collections
        if isinstance(collection, mcollections.QuadMesh)
    ]
    hdbg.dassert_eq(len(meshes), 1, "Expected 1 map on the axes")
    mesh = meshes[0]
    hdbg.dassert_is_not(mesh.colorbar, None, "Expected a colorbar")
    mesh.colorbar.remove()
    return mesh


# #############################################################################
# Figures
# #############################################################################


def _make_winner_heatmaps() -> str:
    """
    Draw the `P(winner)` maps of tennis and pickleball at the defaults of Cell
    2.1, side by side, with one colorbar and one legend.

    The settings string of tennis is `sport=Tennis side=deuce x1=-2.1 y1=3.2
    std_x2=0.5 std_y2=1.0 ball_speed=25.0 t_r=0.2 v_p=3.0 seed=1 n_x=10 n_y=15
    n_samples=5000 contact_y=12.9 t_b=0.0 c=0.6`.

    :return: the path of the figure
    """
    _LOG.debug("Drawing the maps of the 2 sports")
    serves = {"Tennis": (-2.1, 3.2), "Pickleball": (-1.5, 4.4)}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 5.4))
    sports = (racket_params.TENNIS, racket_params.PICKLEBALL)
    for ax, sport in zip(axes, sports):
        court = sport.court
        return_params = rosfrsnrs0spu.get_return_params(
            sport.name, model=_PAPER_MODEL.name
        )
        contact_xy = rosfrsnrs0spu.compute_contact_point(
            serves[sport.name], "deuce", return_params.contact_y_m, court
        )
        n_x, n_y = rosfrsnrs0spu.HEATMAP_GRID_SIZE[sport.name]
        heatmap = rosfrsnrs0spu.compute_winner_heatmap(
            contact_xy,
            (0.5, 1.0),
            rosfrsnrs0spu.WINNER_BALL_SPEED_MPS[sport.name],
            racket_params.DEFAULT_PLAYER.reaction_time_s,
            _PAPER_MODEL.move_speed_mps,
            court,
            n_x,
            n_y,
            rosfrsnrs0spu.HEATMAP_N_SAMPLES,
            1,
            t_b_s=return_params.t_b_s,
            bounce_speed_ratio=return_params.bounce_speed_ratio,
        )
        best = rosfrsnrs0spu.find_best_target(heatmap)
        n_region = int(rosfrsnrs0spu.find_best_region(heatmap).sum())
        _LOG.info(
            "%s map: contact point (%.2f, %.2f), best target (%.2f, %.2f),"
            " P(winner) %.4f, region %s of %s cells",
            sport.name,
            *contact_xy,
            best["x_m"],
            best["y_m"],
            best["p_winner"],
            n_region,
            len(heatmap),
        )
        rosfrsnrs0spu.plot_winner_heatmap(ax, heatmap, court, contact_xy)
        _shrink_star(ax)
        mesh = _remove_colorbar(ax)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_title(sport.name, fontsize=10)
    axes[0].set_ylabel("y (m)")
    # The label of the right map would fall on the left one.
    axes[1].set_ylabel("")
    _add_shared_legend(fig, axes[0], has_returner=True)
    fig.colorbar(mesh, ax=list(axes), shrink=0.8, label=_P_WIN_LABEL)
    path = os.path.join(_FIGURES_DIR, "winner_heatmaps.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _make_rl_maps_pickleball() -> str:
    """
    Draw the brute force and the Monte Carlo maps of the middle pickleball
    serve, side by side, with one colorbar.

    The settings are those of the full run of notebook 06: 1000 points per
    target from the reset seed 1000 for the brute force, and 5000 samples with
    seed 2 for the Monte Carlo map.

    :return: the path of the figure
    """
    _LOG.debug("Drawing the pickleball maps of the env")
    sport = racket_params.PICKLEBALL
    court = sport.court
    env = rosfrsnrs0rru.build_env(
        sport,
        move_speed_mps=_PAPER_MODEL.move_speed_mps,
        return_params=rosfrsnrs0spu.get_return_params(
            sport.name, model=_PAPER_MODEL.name
        ),
    )
    config = rosfrsnrs0rru.get_experiment_config(True)
    n_side = config.n_serves_per_side
    serves = rosfrsnrs0rru.get_eval_serves(env, n_side, n_side)
    serve_xy = serves[n_side**2 // 2]
    heatmaps = {
        "Brute force (environment)": rosfrsnrs0rru.compute_env_heatmap(
            env, serve_xy, config.n_samples, config.env_seed
        ),
        "Monte Carlo map (Sec. IV-H)": rosfrsnrs0rru.compute_m2_heatmap(
            env, serve_xy, config.m2_n_samples, config.m2_seed
        ),
    }
    comparison = rosfrsnrs0rru.compare_heatmaps(*heatmaps.values())
    _LOG.info("Pickleball middle serve %s: %s", serve_xy, comparison)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.8))
    for ax, (title, heatmap) in zip(axes, heatmaps.items()):
        rosfrsnrs0spu.plot_winner_heatmap(ax, heatmap, court, serve_xy)
        _shrink_star(ax)
        mesh = _remove_colorbar(ax)
        ax.set_ylim(-court.length_m / 2 - 1, 1.0)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("y (m)")
    # `plot_winner_heatmap()` labels both maps, and the label of the right map
    # falls between the two.
    axes[1].set_ylabel("")
    _add_shared_legend(fig, axes[0])
    fig.colorbar(mesh, ax=list(axes), shrink=0.8, label=_P_WIN_LABEL)
    path = os.path.join(_FIGURES_DIR, "rl_env_vs_m2_pickleball.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# #############################################################################
# Main
# #############################################################################


def main() -> None:
    """
    Write the figures of the paper that come from the code of the project.
    """
    logging.basicConfig(level=logging.INFO)
    for path in (_make_winner_heatmaps(), _make_rl_maps_pickleball()):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
