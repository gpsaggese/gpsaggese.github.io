"""
Fail closed before any offline Milestone 4 work: block the network, set paths.

Importing this module replaces the socket connect functions with a function
that raises, so no code in the process can reach a provider. It also puts the
project root (M1 `caaf_*` modules) and `milestone3/` (`m3_runtime`) on
`sys.path`, read-only.

Import as:

import m4_runtime.offline as m4offl
"""

import os
import pathlib
import socket
import sys

# #############################################################################
# Paths
# #############################################################################

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
M2_DIR = PROJECT / "milestone2"
M3_DIR = PROJECT / "milestone3"
# Frozen M2 outputs with the M4 surrogate dataset (read only).
M2_DIRECT = M2_DIR / "experiments" / "m2_direct_v2"
# Restored M1 checkpoint store of the original runs (read only).
M1_STORE = M2_DIR / "inputs" / "m1_original" / "runs" / "m1_think"
EXPERIMENTS = ROOT / "experiments"


# #############################################################################
# Network block
# #############################################################################


def deny_network(*args: object, **kwargs: object) -> None:
    """
    Refuse any network connection.

    :raises RuntimeError: always
    """
    _ = args, kwargs
    raise RuntimeError("Network prohibited during M4 offline work")


socket.socket.connect = deny_network  # type: ignore[method-assign]
socket.create_connection = deny_network  # type: ignore[assignment]
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
for _path in (M3_DIR, PROJECT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
