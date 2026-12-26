#!/usr/bin/env python

"""
Generate the static figures used by the Lesson02.4 slides.

The script writes into `msml610/lectures_source/figures`:
- `L02.4.Gradient_descent_contour.jpg`: gradient descent path on the contour
  plot of an elongated quadratic function

Run from any directory:
> L02_04_generate_slide_figures.py

Import as:

import msml610.tutorials.figures.L02_04_generate_slide_figures as mtfl0gsfi
"""

import argparse
import logging
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import helpers.hdbg as hdbg
import helpers.hparser as hparser

_LOG = logging.getLogger(__name__)


def _plot_gradient_descent_contour(file_name: str) -> None:
    """
    Plot the path of gradient descent over the contour lines of a function.

    The function is E(w1, w2) = (w1^2 + 8 w2^2) / 2.

    :param file_name: path of the image file to write
    """
    curvatures = np.array([1.0, 8.0])
    learning_rate = 0.21
    num_steps = 20
    # Run gradient descent.
    path = [np.array([-4.0, 1.5])]
    for _ in range(num_steps):
        gradient = curvatures * path[-1]
        path.append(path[-1] - learning_rate * gradient)
    w1_path, w2_path = np.array(path).T
    # Plot.
    w1, w2 = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-2.5, 2.5, 300))
    error = (curvatures[0] * w1**2 + curvatures[1] * w2**2) / 2
    fig, ax = plt.subplots(figsize=(4, 3.2))
    levels = np.linspace(0, np.sqrt(error.max()), 14) ** 2
    ax.contourf(w1, w2, error, levels=levels, cmap="viridis")
    ax.contour(w1, w2, error, levels=levels, colors="black", linewidths=0.5)
    ax.plot(w1_path, w2_path, color="red", marker="o", markersize=4)
    ax.set_xlabel(r"$w_1$")
    ax.set_ylabel(r"$w_2$")
    fig.tight_layout()
    fig.savefig(file_name, dpi=200)
    plt.close(fig)


# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    figures_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "lectures_source",
        "figures",
    )
    hdbg.dassert_dir_exists(figures_dir)
    file_name = os.path.join(figures_dir, "L02.4.Gradient_descent_contour.jpg")
    _plot_gradient_descent_contour(file_name)
    _LOG.info("Saved '%s'", file_name)


if __name__ == "__main__":
    _main(_parse())
