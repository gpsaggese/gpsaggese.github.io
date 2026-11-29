"""
The Tukey policy: a tool tower that picks tool calls and a decoder tower that
emits a DAG.

Both towers have the same encoder architecture (separate weights): per-node and
per-pair MLPs, one round of message passing with mean and max pooling, and a
global summary. There are no index embeddings, so relabelling the variables
relabels the outputs. Every module works on a batch of states with the same
number of variables (leading batch dimension); the single-state methods add
and remove that dimension.

Decoder: node utilities `u` define a Plackett-Luce distribution over causal
orders; given an order, each pair `i` before `j` gets the edge i -> j with
probability `sigmoid(l_ij)`. Every emitted graph is acyclic, any DAG can be
emitted, and `log p(G, order) = log PL(order) + sum of Bernoulli terms` is
exact, so policy gradients use exactly the graph that is scored.

Tool head: a masked softmax over the legal tool calls and STOP; each candidate
is scored from the embeddings of the variables it involves. Its first layer is
factorised (a linear map of each embedding slot, then a sum), so per-candidate
inputs are never materialised.

A value head on the tool tower (`state_value`) predicts the return from a
state; it reads detached embeddings, so it never changes the policy's features,
and serves only as a baseline.

Import as:

import tukey_policy as tpolic
"""

import hashlib
import http.client
import logging
import os
import urllib.request
import uuid
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

import helpers.hdbg as hdbg
import tukey_features as tfeat
import tukey_tools as ttools

_LOG = logging.getLogger(__name__)

# Candidate types of the tool head; the Milestone 4 tool set appends
# "mutual_info", so the Milestone 3 type indices are unchanged.
_TYPES = (
    "ci_1",
    "ci_2",
    "regress_1",
    "regress_2",
    "lingam",
    "nongauss",
    "variance",
    "stop",
)
_TYPE_INDEX = {name: k for k, name in enumerate(_TYPES + ("mutual_info",))}


def _n_types(toolset: str) -> int:
    """
    Count the candidate types of a tool set.

    :param toolset: key of `ttools.TOOLSETS`
    :return: number of type embeddings
    """
    n_types = len(_TYPES) + int(ttools.MUTUAL_INFO in ttools.TOOLSETS[toolset])
    return n_types


Batch = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _mlp(n_in: int, n_hidden: int, n_out: int) -> torch.nn.Module:
    """
    Build a two-layer perceptron.

    :param n_in: input width
    :param n_hidden: hidden width
    :param n_out: output width
    :return: module
    """
    mlp = torch.nn.Sequential(
        torch.nn.Linear(n_in, n_hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(n_hidden, n_out),
    )
    return mlp


def stack_observations(
    observations: Sequence[tfeat.Observation],
    *,
    dtype: torch.dtype = torch.float32,
) -> Batch:
    """
    Stack observations with the same number of variables into tensors.

    :param observations: observations
    :param dtype: tensor type
    :return: node (B, d, F_node), pair (B, d, d, F_pair), global (B, F_glob)
    """
    node = torch.as_tensor(np.stack([o.node for o in observations]), dtype=dtype)
    pair = torch.as_tensor(np.stack([o.pair for o in observations]), dtype=dtype)
    glob = torch.as_tensor(np.stack([o.glob for o in observations]), dtype=dtype)
    return node, pair, glob


# #############################################################################
# Encoder
# #############################################################################


class Encoder(torch.nn.Module):
    """
    Embed nodes, ordered pairs and the global state of a batch of states.
    """

    def __init__(self, *, hidden: int = 64, toolset: str = "m3") -> None:
        """
        Build the encoder.

        :param hidden: embedding width
        :param toolset: tool set, which fixes the pair-feature width
        """
        super().__init__()
        n_node = len(tfeat.NODE_FEATURES)
        n_pair = len(tfeat.pair_features(toolset))
        n_glob = len(tfeat.GLOBAL_FEATURES)
        self.hidden = hidden
        self.node_in = _mlp(n_node + n_glob, hidden, hidden)
        self.pair_in = _mlp(n_pair + n_glob, hidden, hidden)
        self.node_update = _mlp(5 * hidden, hidden, hidden)
        self.pair_update = _mlp(3 * hidden, hidden, hidden)
        self.glob_out = _mlp(n_glob + 2 * hidden, hidden, hidden)

    def forward(
        self, node: torch.Tensor, pair: torch.Tensor, glob: torch.Tensor
    ) -> Batch:
        """
        Embed a batch of states.

        :param node: node features (B, d, F_node)
        :param pair: pair features (B, d, d, F_pair)
        :param glob: global features (B, F_glob)
        :return: node (B, d, H), pair (B, d, d, H) and global (B, H) embeddings
        """
        n_batch, n_nodes = node.shape[0], node.shape[1]
        glob_node = glob[:, None, :].expand(n_batch, n_nodes, -1)
        glob_pair = glob[:, None, None, :].expand(n_batch, n_nodes, n_nodes, -1)
        node_h = torch.relu(self.node_in(torch.cat([node, glob_node], dim=-1)))
        pair_h = torch.relu(self.pair_in(torch.cat([pair, glob_pair], dim=-1)))
        # Pool over the other variables, excluding the diagonal.
        off_diag = ~torch.eye(n_nodes, dtype=torch.bool)
        mask = off_diag[None, :, :, None].to(pair_h.dtype)
        n_others = max(1, n_nodes - 1)
        out_mean = (pair_h * mask).sum(dim=2) / n_others
        in_mean = (pair_h * mask).sum(dim=1) / n_others
        if n_nodes > 1:
            very_negative = torch.finfo(pair_h.dtype).min
            masked = pair_h.masked_fill(
                ~off_diag[None, :, :, None], very_negative
            )
            out_max = masked.max(dim=2).values
            in_max = masked.max(dim=1).values
        else:
            out_max = torch.zeros_like(node_h)
            in_max = torch.zeros_like(node_h)
        node_h = torch.relu(
            self.node_update(
                torch.cat([node_h, out_mean, out_max, in_mean, in_max], dim=-1)
            )
        )
        node_i = node_h[:, :, None, :].expand(n_batch, n_nodes, n_nodes, -1)
        node_j = node_h[:, None, :, :].expand(n_batch, n_nodes, n_nodes, -1)
        pair_h = torch.relu(
            self.pair_update(torch.cat([pair_h, node_i, node_j], dim=-1))
        )
        n_pairs = max(1, n_nodes * (n_nodes - 1))
        pair_mean = (pair_h * mask).sum(dim=(1, 2)) / n_pairs
        glob_h = torch.relu(
            self.glob_out(
                torch.cat([glob, node_h.mean(dim=1), pair_mean], dim=-1)
            )
        )
        return node_h, pair_h, glob_h


# #############################################################################
# Decoder: Plackett-Luce order, then Bernoulli edges along it
# #############################################################################


def _precedence(orders: torch.Tensor) -> torch.Tensor:
    """
    Compute "i comes before j" for each order.

    :param orders: node orders (..., d), first node first
    :return: boolean tensor (..., d, d), True where i precedes j
    """
    n_nodes = orders.shape[-1]
    ranks = torch.arange(n_nodes).expand(orders.shape).contiguous()
    position = torch.empty_like(orders).scatter_(-1, orders, ranks)
    before = position.unsqueeze(-1) < position.unsqueeze(-2)
    return before


def order_edge_log_prob(
    u: torch.Tensor,
    logits: torch.Tensor,
    orders: torch.Tensor,
    B: torch.Tensor,
) -> torch.Tensor:
    """
    Compute `log p(G, order)` of sampled graphs.

    Leading dimensions are batch dimensions: `u` (..., d) and `logits`
    (..., d, d) are shared by the M samples in `orders` (..., M, d) and `B`
    (..., M, d, d).

    :param u: node utilities
    :param logits: edge logits
    :param orders: node orders, first node first
    :param B: graphs, with edges only along their order
    :return: log-probabilities (..., M)
    """
    u_rep = u.unsqueeze(-2).expand(orders.shape)
    u_ordered = torch.gather(u_rep, -1, orders)
    # log PL = sum_k [u_(k) - logsumexp(u_(k..d))].
    tail_lse = torch.logcumsumexp(u_ordered.flip(-1), dim=-1).flip(-1)
    log_p_order = (u_ordered - tail_lse).sum(dim=-1)
    before = _precedence(orders).to(logits.dtype)
    B = B.to(logits.dtype)
    logits = logits.unsqueeze(-3)
    log_bern = B * torch.nn.functional.logsigmoid(logits) + (
        1 - B
    ) * torch.nn.functional.logsigmoid(-logits)
    log_p_edges = (log_bern * before).sum(dim=(-1, -2))
    return log_p_order + log_p_edges


def sample_graphs(
    u: torch.Tensor,
    logits: torch.Tensor,
    n_samples: int,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample orders (Gumbel-top-k) and edges along them.

    :param u: node utilities (..., d)
    :param logits: edge logits (..., d, d)
    :param n_samples: graphs per state (M)
    :param generator: random generator
    :return: orders (..., M, d) and graphs (..., M, d, d) as integer tensors
    """
    with torch.no_grad():
        u_rep = u.unsqueeze(-2).expand(*u.shape[:-1], n_samples, u.shape[-1])
        uniform = torch.rand(u_rep.shape, generator=generator, dtype=u.dtype)
        gumbel = -torch.log(-torch.log(uniform.clamp_min(1e-12)))
        orders = torch.argsort(u_rep + gumbel, dim=-1, descending=True)
        before = _precedence(orders)
        probs = torch.sigmoid(logits).unsqueeze(-3)
        coins = torch.rand(before.shape, generator=generator, dtype=u.dtype)
        B = ((coins < probs) & before).long()
    return orders, B


def greedy_graph(u: torch.Tensor, logits: torch.Tensor) -> np.ndarray:
    """
    Decode the most likely order and the edges with probability above 1/2.

    :param u: node utilities (d,)
    :param logits: edge logits (d, d)
    :return: DAG adjacency
    """
    with torch.no_grad():
        order = torch.argsort(u, descending=True)
        before = _precedence(order)
        B = ((logits > 0) & before).long()
    return B.numpy()


def topological_order(B: np.ndarray, u: np.ndarray) -> List[int]:
    """
    Order a DAG's nodes, taking the available node with the largest utility.

    A node is available once all its parents are placed. Used to give an
    expert's DAG an order the decoder already favours; it need not be the
    most likely of the DAG's topological orders.

    :param B: DAG adjacency
    :param u: node utilities
    :return: order with every parent before its children
    """
    n_nodes = B.shape[0]
    in_degree = B.sum(axis=0).astype(int)
    remaining = set(range(n_nodes))
    order = []
    while remaining:
        ready = [k for k in remaining if in_degree[k] == 0]
        hdbg.dassert_lt(0, len(ready), "Graph has a cycle")
        node = max(ready, key=lambda k: (u[k], -k))
        order.append(node)
        remaining.remove(node)
        for child in np.flatnonzero(B[node]):
            in_degree[child] -= 1
    return order


# #############################################################################
# Tool head
# #############################################################################


def _candidate_index(
    actions: List[ttools.Action], n_nodes: int
) -> Dict[str, torch.Tensor]:
    """
    Precompute which embeddings each candidate action reads.

    Each candidate has a pair slot (up to 2 ordered pairs), three node slots
    (node A, node B, conditioning set; up to 2 nodes each) and a context slot
    (up to 8 ordered pairs linking a CI test's conditioning variables to its
    pair, or a regression's two predictors), averaged with the given weights;
    index `n_nodes` (nodes) or `n_nodes**2` (pairs) points at a zero row.

    :param actions: candidate actions (tool calls, then STOP)
    :param n_nodes: number of variables
    :return: averaging matrices `pair`, `context` (n_candidates, d**2 + 1)
        and `nodes` (3, n_candidates, d + 1), and candidate `types`
    """
    null_node = n_nodes
    null_pair = n_nodes * n_nodes
    n_cand = len(actions)
    pair_idx = np.full((n_cand, 2), null_pair)
    node_idx = np.full((n_cand, 3, 2), null_node)
    context_idx = np.full((n_cand, 8), null_pair)
    pair_w = np.zeros((n_cand, 2))
    node_w = np.zeros((n_cand, 3, 2))
    context_w = np.zeros((n_cand, 8))
    types = np.zeros(n_cand, dtype=int)
    for c, action in enumerate(actions):
        args = action.args
        if action.kind == ttools.CI_TEST:
            i, j, cond = args[0], args[1], args[2:]
            pair_idx[c] = (i * n_nodes + j, j * n_nodes + i)
            pair_w[c] = 0.5
            node_idx[c, 0] = (i, j)
            node_w[c, 0] = 0.5
            node_idx[c, 2, : len(cond)] = cond
            node_w[c, 2, : len(cond)] = 1.0 / len(cond)
            # Context: how each conditioning variable relates to i and j.
            links = []
            for k in cond:
                links += [i * n_nodes + k, k * n_nodes + i]
                links += [j * n_nodes + k, k * n_nodes + j]
            context_idx[c, : len(links)] = links
            context_w[c, : len(links)] = 1.0 / len(links)
            types[c] = _TYPE_INDEX[f"ci_{len(cond)}"]
        elif action.kind == ttools.REGRESS:
            target, preds = args[0], args[1:]
            pair_idx[c, : len(preds)] = [p * n_nodes + target for p in preds]
            pair_w[c, : len(preds)] = 1.0 / len(preds)
            node_idx[c, 0, 0] = target
            node_w[c, 0, 0] = 1.0
            node_idx[c, 1, : len(preds)] = preds
            node_w[c, 1, : len(preds)] = 1.0 / len(preds)
            if len(preds) == 2:
                # Context: how the two predictors relate to each other.
                p_1, p_2 = preds
                context_idx[c, :2] = (p_1 * n_nodes + p_2, p_2 * n_nodes + p_1)
                context_w[c, :2] = 0.5
            types[c] = _TYPE_INDEX[f"regress_{len(preds)}"]
        elif action.kind == ttools.LINGAM_DIR:
            i, j = args
            pair_idx[c] = (i * n_nodes + j, j * n_nodes + i)
            pair_w[c] = 0.5
            node_idx[c, 0] = (i, j)
            node_w[c, 0] = 0.5
            types[c] = _TYPE_INDEX["lingam"]
        elif action.kind == ttools.MUTUAL_INFO:
            i, j = args
            pair_idx[c] = (i * n_nodes + j, j * n_nodes + i)
            pair_w[c] = 0.5
            node_idx[c, 0] = (i, j)
            node_w[c, 0] = 0.5
            types[c] = _TYPE_INDEX["mutual_info"]
        elif action.kind in (ttools.NONGAUSS, ttools.VARIANCE):
            node_idx[c, 0, 0] = args[0]
            node_w[c, 0, 0] = 1.0
            types[c] = _TYPE_INDEX[action.kind]
        elif action.kind == ttools.STOP:
            types[c] = _TYPE_INDEX["stop"]
        else:
            raise ValueError(f"Unknown action '{action.kind}'")
    # Turn the (index, weight) lists into dense averaging matrices, so a slot's
    # contribution is one matrix product with the projected embedding table.
    rows = np.arange(n_cand)
    pair_matrix = np.zeros((n_cand, null_pair + 1))
    context_matrix = np.zeros((n_cand, null_pair + 1))
    node_matrices = np.zeros((3, n_cand, null_node + 1))
    for k in range(pair_idx.shape[1]):
        np.add.at(pair_matrix, (rows, pair_idx[:, k]), pair_w[:, k])
    for k in range(context_idx.shape[1]):
        np.add.at(context_matrix, (rows, context_idx[:, k]), context_w[:, k])
    for slot in range(3):
        for k in range(node_idx.shape[2]):
            np.add.at(
                node_matrices[slot],
                (rows, node_idx[:, slot, k]),
                node_w[:, slot, k],
            )
    index = {
        "pair": torch.as_tensor(pair_matrix),
        "context": torch.as_tensor(context_matrix),
        "nodes": torch.as_tensor(node_matrices),
        "types": torch.as_tensor(types),
    }
    return index


class ToolHead(torch.nn.Module):
    """
    Score every candidate tool call and STOP for a batch of states.
    """

    def __init__(self, *, hidden: int = 64, n_types: int = len(_TYPES)) -> None:
        """
        Build the head.

        :param hidden: embedding width
        :param n_types: number of candidate types (`_n_types()`)
        """
        super().__init__()
        # Factorised first layer: one linear map per slot, then a sum.
        self.proj_pair = torch.nn.Linear(hidden, hidden, bias=False)
        self.proj_context = torch.nn.Linear(hidden, hidden, bias=False)
        self.proj_nodes = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, hidden, bias=False) for _ in range(3)]
        )
        self.proj_glob = torch.nn.Linear(hidden, hidden)
        self.type_embedding = torch.nn.Embedding(n_types, hidden)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(
        self,
        node_h: torch.Tensor,
        pair_h: torch.Tensor,
        glob_h: torch.Tensor,
        index: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute one logit per candidate and state.

        :param node_h: node embeddings (B, d, H)
        :param pair_h: pair embeddings (B, d, d, H)
        :param glob_h: global embeddings (B, H)
        :param index: output of `_candidate_index()`
        :return: logits (B, n_candidates)
        """
        n_batch, n_nodes, hidden = node_h.shape
        dtype = node_h.dtype
        zeros = node_h.new_zeros(n_batch, 1, hidden)
        node_table = torch.cat([node_h, zeros], dim=1)
        pair_table = torch.cat(
            [pair_h.reshape(n_batch, n_nodes * n_nodes, hidden), zeros], dim=1
        )
        # (n_candidates, rows) @ (B, rows, H) -> (B, n_candidates, H).
        hidden_sum = torch.matmul(
            index["pair"].to(dtype), self.proj_pair(pair_table)
        )
        hidden_sum = hidden_sum + torch.matmul(
            index["context"].to(dtype), self.proj_context(pair_table)
        )
        for slot, proj in enumerate(self.proj_nodes):
            hidden_sum = hidden_sum + torch.matmul(
                index["nodes"][slot].to(dtype), proj(node_table)
            )
        hidden_sum = hidden_sum + self.proj_glob(glob_h)[:, None, :]
        hidden_sum = hidden_sum + self.type_embedding(index["types"])[None]
        logits = self.out(torch.relu(hidden_sum)).squeeze(-1)
        return logits


# #############################################################################
# TukeyPolicy
# #############################################################################


class TukeyPolicy(torch.nn.Module):
    """
    Tool tower and decoder tower with separate weights, plus a value head.
    """

    def __init__(self, *, hidden: int = 64, toolset: str = "m3") -> None:
        """
        Build the policy.

        :param hidden: embedding width
        :param toolset: tools the policy may call (key of `ttools.TOOLSETS`)
        """
        super().__init__()
        self.hidden = hidden
        self.toolset = toolset
        self.tool_encoder = Encoder(hidden=hidden, toolset=toolset)
        self.tool_head = ToolHead(hidden=hidden, n_types=_n_types(toolset))
        self.decoder_encoder = Encoder(hidden=hidden, toolset=toolset)
        self.node_score = _mlp(2 * hidden, hidden, 1)
        self.edge_score = _mlp(2 * hidden, hidden, 1)
        self.value_head = _mlp(2 * hidden, hidden, 1)
        self._candidates: Dict[
            int, Tuple[List[ttools.Action], Dict[str, torch.Tensor]]
        ] = {}

    @property
    def dtype(self) -> torch.dtype:
        """
        Floating-point type of the parameters.
        """
        return next(self.parameters()).dtype

    def candidates(
        self, n_nodes: int
    ) -> Tuple[List[ttools.Action], Dict[str, torch.Tensor]]:
        """
        Return all candidate actions for d variables (tool calls, then STOP).

        :param n_nodes: number of variables
        :return: actions and their embedding index
        """
        if n_nodes not in self._candidates:
            actions = ttools.enumerate_tool_actions(
                n_nodes, toolset=self.toolset
            )
            actions.append(ttools.Action(ttools.STOP))
            index = _candidate_index(actions, n_nodes)
            self._candidates[n_nodes] = (actions, index)
        return self._candidates[n_nodes]

    def tool_log_probs_batch(
        self, batch: Batch, legal: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute log-probabilities of every candidate and the state values.

        :param batch: stacked observations (`stack_observations()`)
        :param legal: boolean mask (B, n_candidates)
        :return: log-probabilities (B, n_candidates), -inf when illegal, and
            state values (B,) from the value head (detached features)
        """
        node_h, pair_h, glob_h = self.tool_encoder(*batch)
        _, index = self.candidates(node_h.shape[1])
        logits = self.tool_head(node_h, pair_h, glob_h, index)
        legal_t = torch.as_tensor(legal, dtype=torch.bool)
        logits = logits.masked_fill(~legal_t, float("-inf"))
        log_probs = torch.log_softmax(logits, dim=-1)
        summary = torch.cat([glob_h, node_h.mean(dim=1)], dim=-1).detach()
        values = self.value_head(summary).squeeze(-1)
        return log_probs, values

    def decoder_params_batch(
        self, batch: Batch
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute order utilities and edge logits for a batch of states.

        :param batch: stacked observations
        :return: `u` (B, d) and `logits` (B, d, d)
        """
        node_h, pair_h, glob_h = self.decoder_encoder(*batch)
        n_batch, n_nodes = node_h.shape[0], node_h.shape[1]
        glob_node = glob_h[:, None, :].expand(n_batch, n_nodes, -1)
        glob_pair = glob_h[:, None, None, :].expand(
            n_batch, n_nodes, n_nodes, -1
        )
        u = self.node_score(torch.cat([node_h, glob_node], dim=-1)).squeeze(-1)
        logits = self.edge_score(torch.cat([pair_h, glob_pair], dim=-1)).squeeze(
            -1
        )
        return u, logits

    def tool_log_probs(
        self, obs: tfeat.Observation, legal: np.ndarray
    ) -> torch.Tensor:
        """
        Compute log-probabilities of every candidate for one state.

        :param obs: observation
        :param legal: boolean mask over `candidates(d)`
        :return: log-probabilities (n_candidates,), -inf when illegal
        """
        batch = stack_observations([obs], dtype=self.dtype)
        log_probs, _ = self.tool_log_probs_batch(batch, legal[None])
        return log_probs[0]

    def decoder_params(
        self, obs: tfeat.Observation
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the order utilities and edge logits for one state.

        :param obs: observation
        :return: `u` (d,) and `logits` (d, d)
        """
        batch = stack_observations([obs], dtype=self.dtype)
        u, logits = self.decoder_params_batch(batch)
        return u[0], logits[0]


def load_checkpoint(path: str) -> Tuple["TukeyPolicy", Dict[str, Any]]:
    """
    Load a policy saved by `tukey_train.py`, checking its feature layout.

    Checkpoints from before tool sets existed are Milestone 3 policies;
    half-precision copies (the notebooks' demo checkpoints) load as float32.
    Only tensors and plain values are read (`weights_only=True`), so loading a
    checkpoint file cannot run code stored in it.

    :param path: checkpoint file
    :return: policy in evaluation mode and its training configuration
    """
    state = torch.load(path, weights_only=True)
    toolset = state["config"].get("toolset", "m3")
    hdbg.dassert_eq(
        state["feature_schema"],
        tfeat.schema_hash(toolset),
        "The checkpoint was trained on another feature layout",
    )
    policy = TukeyPolicy(hidden=state["config"]["hidden"], toolset=toolset)
    # `float()` returns a float32 tensor unchanged.
    state_dict = {
        key: value.float() if value.is_floating_point() else value
        for key, value in state["state_dict"].items()
    }
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy, state["config"]


# The notebooks' demo checkpoint: one Milestone 3 policy (seed 0 of
# `tukey_train.py --preset m3_main`) in half precision, 385 KB. The project
# commits no binary files, so the file is kept in the team's Drive folder and
# downloaded on first use. `tukey_eval.py demo_checkpoint` writes such a file;
# after replacing the one in Drive, update the address and the SHA-256 here.
DEMO_CHECKPOINT_PATH = "checkpoints/m3_main_s0_fp16.pt"
DEMO_CHECKPOINT_URL = (
    "https://drive.google.com/uc?export=download"
    "&id=1orkgcE6h4lA5fRDzEGHMnxaNlqlWaOJp"
)
DEMO_CHECKPOINT_SHA256 = (
    "71dd63bc1cff3f8188193e5952239e0aaad2d42b917fe71ca2975dd4d102e32c"
)


def _sha256_file(path: str) -> str:
    """
    Compute the SHA256 digest of a file.

    :param path: file to hash
    :return: hex digest
    """
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def fetch_checkpoint(
    path: str, url: str, sha256: str, *, timeout: float = 60.0
) -> str:
    """
    Return `path`, downloading the file from `url` when it is not there.

    A file already at `path` with the expected SHA-256 is used as it is, so
    only the first run needs the network; a file with another SHA-256 is
    replaced, with a warning. The download is checked in memory and written
    only when its SHA-256 matches, so a wrong file (for example the web page
    that a link without public sharing returns) never reaches the disk.

    :param path: where the file is kept; its directory must exist
    :param url: address the file is downloaded from
    :param sha256: expected SHA-256 of the file, as a hex string
    :param timeout: seconds to wait for the server
    :return: `path`
    """
    rejected = ""
    if os.path.exists(path):
        if _sha256_file(path) == sha256:
            return path
        # The hint below asks for a file saved at this very path, so every
        # message says that the one there now was not accepted.
        rejected = (
            f" The file now at {path} has another SHA-256 and is not used."
        )
    # The directory is not created: a missing one means a wrong working
    # directory (the notebooks run from the project folder).
    dir_name = os.path.dirname(path) or "."
    hdbg.dassert(
        os.path.isdir(dir_name),
        "'%s' is not a directory: run from the project folder",
        dir_name,
    )
    by_hand = (
        f"download it by hand from {url} (check the link's sharing) and save"
        f" it as {path}.{rejected}"
    )
    _LOG.info("Downloading %s to %s", url, path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = response.read()
    except (OSError, http.client.HTTPException, ValueError) as e:
        # `HTTPException`: the connection dropped before the end of the file;
        # `ValueError`: an address that `urllib` cannot open.
        raise OSError(f"Cannot download the file ({e}); {by_hand}") from e
    hdbg.dassert_eq(
        hashlib.sha256(data).hexdigest(),
        sha256,
        "The downloaded file is not the expected one; %s",
        by_hand,
    )
    # Write beside `path` and rename, so a partial file never has its name.
    # `open()` gives the file the permissions of any new file; a `tempfile`
    # would be readable by its owner only, and a container that runs as root
    # would leave a file that the host user cannot read.
    tmp_path = os.path.join(dir_name, f"tmp.{uuid.uuid4().hex}")
    try:
        with open(tmp_path, "xb") as file:
            file.write(data)
        if rejected:
            _LOG.warning("Replacing %s, which had another SHA-256", path)
        os.replace(tmp_path, path)
    finally:
        # Still there only when the write or the rename failed.
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return path


# States per tool-head pass: 256 up to the largest Milestone 3 candidate list
# (856 calls and STOP at d = 8), proportionally fewer for longer lists, so
# memory stays bounded on large graphs (about 11,300 candidates at d = 15).
_TOOL_CHUNK = 256
_TOOL_CHUNK_CANDIDATES = 857


def tool_chunk(policy: TukeyPolicy, n_nodes: int) -> int:
    """
    Return the states per tool-head pass for graphs of d variables.

    :param policy: policy
    :param n_nodes: number of variables
    :return: `_TOOL_CHUNK` up to `_TOOL_CHUNK_CANDIDATES` candidates, fewer
        beyond
    """
    n_candidates = len(policy.candidates(n_nodes)[0])
    size = _TOOL_CHUNK
    if n_candidates > _TOOL_CHUNK_CANDIDATES:
        size = max(1, _TOOL_CHUNK * _TOOL_CHUNK_CANDIDATES // n_candidates)
    return size


# Per candidate list: the list itself (kept so its id is never reused), each
# action's position and the STOP mask. `TukeyPolicy.candidates()` returns the
# same list for every state of a graph size, so this holds a few entries.
_LEGAL_INDEX: Dict[
    int, Tuple[List[ttools.Action], Dict[ttools.Action, int], np.ndarray]
] = {}


def legal_mask(
    actions: List[ttools.Action], evidence: ttools.Evidence
) -> np.ndarray:
    """
    Mark which candidates are legal: unused tool calls within budget, and STOP.

    Only the calls already made are looked up (their positions are indexed once
    per candidate list), instead of testing every candidate against the
    evidence at every step.

    :param actions: candidates from `TukeyPolicy.candidates()`
    :param evidence: evidence so far
    :return: boolean mask
    """
    entry = _LEGAL_INDEX.get(id(actions))
    if entry is None or entry[0] is not actions:
        positions = {a: k for k, a in enumerate(actions)}
        is_stop = np.array([a.kind == ttools.STOP for a in actions], dtype=bool)
        entry = (actions, positions, is_stop)
        _LEGAL_INDEX[id(actions)] = entry
    _, positions, is_stop = entry
    if evidence.budget_left > 0:
        # STOP is never in the evidence, so it stays legal.
        mask = np.ones(len(actions), dtype=bool)
        for action in evidence.results:
            k = positions.get(action)
            if k is not None:
                mask[k] = False
    else:
        mask = is_stop.copy()
    return mask


# #############################################################################
# PolicyAgent
# #############################################################################


class PolicyAgent:
    """
    Play a `TukeyPolicy` through the scripted-agent interface.
    """

    def __init__(
        self,
        policy: TukeyPolicy,
        *,
        greedy: bool,
        seed: int = 0,
    ) -> None:
        """
        Wrap a policy.

        :param policy: policy whose tool tower picks calls and whose decoder
            emits the graph
        :param greedy: take the most likely action and graph
        :param seed: seed of the sampling generator
        """
        self.policy = policy
        self.greedy = greedy
        self.generator = torch.Generator().manual_seed(seed)

    def next_action(self, evidence: ttools.Evidence) -> ttools.Action:
        """
        Pick the next tool call or STOP.

        :param evidence: evidence so far
        :return: action
        """
        hdbg.dassert_eq(
            evidence.toolset,
            self.policy.toolset,
            "The evidence and the policy must use the same tool set",
        )
        actions, _ = self.policy.candidates(evidence.n_nodes)
        legal = legal_mask(actions, evidence)
        with torch.no_grad():
            log_probs = self.policy.tool_log_probs(
                tfeat.featurize(evidence), legal
            )
        if self.greedy:
            choice = int(torch.argmax(log_probs))
        else:
            choice = int(
                torch.multinomial(log_probs.exp(), 1, generator=self.generator)
            )
        return actions[choice]

    def emit_graph(self, evidence: ttools.Evidence) -> List[Tuple[int, int]]:
        """
        Decode a DAG from the evidence.

        :param evidence: evidence at the end of the episode
        :return: edges `[(parent, child), ...]`
        """
        hdbg.dassert_eq(
            evidence.toolset,
            self.policy.toolset,
            "The evidence and the policy must use the same tool set",
        )
        with torch.no_grad():
            u, logits = self.policy.decoder_params(tfeat.featurize(evidence))
        if self.greedy:
            B = greedy_graph(u, logits)
        else:
            _, B_t = sample_graphs(u, logits, 1, self.generator)
            B = B_t[0].numpy()
        edges = [(int(i), int(j)) for i, j in np.argwhere(B == 1)]
        return edges
