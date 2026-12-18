"""
Positions for drawing the communication networks of `degroot.py`.

Import as:

import network_layout as ntwlay
"""

import numpy as np
import pandas as pd

import degroot as dgrt


def node_positions(n: int, topology: str) -> np.ndarray:
    """
    Place the agents of a network for drawing.

    - `fully connected`: on a circle, agent 0 at the top
    - `hierarchical`: a binary tree, one row per level, root at the top
    - `hub-and-spoke`: the leader at the center, the members on a circle

    :param n: group size
    :param topology: one of `dgrt.TOPOLOGIES`
    :return: `n x 2` coordinates in [-1, 1]
    """
    if topology == "hierarchical":
        depth = np.array([(i + 1).bit_length() - 1 for i in range(n)])
        slot = np.arange(n) - (2**depth - 1)
        x = 2.0 * (slot + 0.5) / 2**depth - 1.0
        y = 1.0 - 2.0 * depth / max(int(depth.max()), 1)
        positions = np.column_stack([x, y])
    else:
        num_on_circle = n if topology == "fully connected" else n - 1
        angles = np.pi / 2 - 2 * np.pi * np.arange(num_on_circle) / num_on_circle
        positions = np.column_stack([np.cos(angles), np.sin(angles)])
        if topology == "hub-and-spoke":
            positions = np.vstack([[0.0, 0.0], positions])
    return positions


def link_segments(
    n: int, topology: str, positions: np.ndarray
) -> pd.DataFrame:
    """
    List the links of a network as segments to draw, each link once.

    :param n: group size
    :param topology: one of `dgrt.TOPOLOGIES`
    :param positions: `n x 2` coordinates from `node_positions()`
    :return: one row per link, with the ends in columns `x`, `y`, `x2`, `y2`
    """
    adjacency = dgrt.build_adjacency(n, topology)
    src, dst = np.nonzero(np.triu(adjacency))
    segments = pd.DataFrame(
        {
            "x": positions[src, 0],
            "y": positions[src, 1],
            "x2": positions[dst, 0],
            "y2": positions[dst, 1],
        }
    )
    return segments
