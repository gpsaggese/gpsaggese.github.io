"""
Read each decision's original reply and pre-decision board from the M1 store.

The store is opened read-only and immutable through `m3_runtime.source`. From
the frozen M2 manifest only identity fields are read (`IDENTITY_FIELDS`); its
oracle fields are never read. Each reply is checked against the reply hash in
the manifest, and each pre-decision checkpoint against the branch and step.

Import as:

import m4_runtime.recorded as m4reco
"""

import hashlib
import json
import logging
import pathlib
from typing import Dict, List

import m4_runtime.offline as m4offl  # noqa: F401  (blocks the network first)

import caaf_chess
import m3_runtime.source as m3sour

_LOG = logging.getLogger(__name__)

# The only fields read from each M2 manifest decision.
IDENTITY_FIELDS = [
    "decision_id",
    "branch_id",
    "step",
    "before_checkpoint",
    "original_reply_sha256",
]


def decision_identities(m2_manifest: pathlib.Path) -> Dict[str, Dict[str, str]]:
    """
    Read the identity fields of every decision in the frozen M2 manifest.

    :param m2_manifest: `m2_direct_v2/experiment_manifest.json`
    :return: identity fields by decision id
    """
    decisions = json.loads(m2_manifest.read_text())["decisions"]
    out = {
        d["decision_id"]: {k: d[k] for k in IDENTITY_FIELDS} for d in decisions
    }
    return out


def load_replies(
    store_root: pathlib.Path,
    identities: Dict[str, Dict[str, str]],
    decision_ids: List[str],
) -> Dict[str, Dict[str, str]]:
    """
    Load the original reply and the board before it, per decision.

    :param store_root: M1 store folder with `manifest.sqlite`
    :param identities: output of `decision_identities()`
    :param decision_ids: decisions to load
    :return: by decision id, `reply` (full text) and `before_fen`
    """
    store = m3sour.RecordedStore(store_root)
    out = {}
    tapes: Dict[str, List[Dict]] = {}
    for decision_id in decision_ids:
        ident = identities[decision_id]
        branch, step = ident["branch_id"], int(ident["step"])
        snap = store.snapshot(ident["before_checkpoint"])
        if snap["branch_id"] != branch or int(snap["step"]) != step - 1:
            raise RuntimeError(f"Checkpoint does not precede {decision_id}")
        if branch not in tapes:
            tapes[branch] = store.read_tape(branch)
        calls = [
            e
            for e in tapes[branch]
            if e["kind"] == "model_call" and e["step"] == step
        ]
        if len(calls) != 1:
            raise RuntimeError(f"Expected one model call for {decision_id}")
        reply = calls[0]["response"]["content"]
        digest = hashlib.sha256(reply.encode()).hexdigest()
        if digest != ident["original_reply_sha256"]:
            raise RuntimeError(f"Reply hash mismatch for {decision_id}")
        game = json.loads(store.get_blob("env", snap["env_hash"]))
        out[decision_id] = {
            "reply": reply,
            "before_fen": caaf_chess.board_of(game).fen(),
        }
    store.close()
    _LOG.debug("Loaded %s replies", len(out))
    return out
