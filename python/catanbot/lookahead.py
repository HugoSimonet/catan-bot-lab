"""Decision-time look-ahead ("imagined futures") on top of a trained policy.

At every decision with at least two plausible moves (policy probability of at
least ``min_prior``; optionally only when the favourite is below ``threshold``),
the top ``k`` moves are each tried in ``sims`` imagined continuations,
simulated in Rust (``catan_core::search``):

- hidden information is re-dealt from the agent's point of view (opponents'
  cards, the dev deck) and the dice are re-seeded, so nothing is peeked at;
- the agent's move is applied, the agent finishes its turn with its own
  policy, opponents are played by a stand-in bot, and the continuation stops
  at the agent's first decision after theirs (``horizon="turn"``, normally the
  start of its next turn) or at the end of the game;
- the agent's own value network scores where each continuation ended up
  (or a separate one, ``value_net``: ``catanbot.value``).

Every candidate sees the same continuations (same re-dealt cards and dice).
The move with the best average score is played, if it beats the policy's
favourite by more than ``margin``; otherwise the policy's favourite is kept.

Two extensions (plan #5, ``catan_core::tree``), both off by default:

- ``tree``: the agent's later moves in each imagined future are picked by a
  search tree (PUCT over the policy's probabilities and the scores found so
  far) instead of always being the policy's favourite. Futures run in waves of
  ``tree_wave`` per candidate, with the scores backed up between waves.
- ``halving``: sequential halving at the root. After each round of ``sims``
  futures per candidate, the better half of the candidates (always with the
  policy's favourite) get ``sims`` more futures, so close calls get more.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from catanbot import layout

#: Game phases in the order of the observation's phase one-hot.
PHASES = ("SetupSettlement", "SetupRoad", "PreRoll", "Discard", "MoveRobber", "Steal", "Main",
          "RoadBuilding", "GameOver")
_PHASE_OFFSET = layout()["global"][0] + 6
#: Most imagined continuations in flight at once (each ending position takes ~7 KB). A bigger search,
#: such as wide opening placements in 512 games at the same moment, is run in chunks. Every setting
#: tuned so far (512 games x 6 moves x 16 futures) stays within one call.
MAX_ROLLOUTS = 65_536


@dataclass
class LookaheadConfig:
    # Defaults chosen on 8,192 games of the first agent (`pipeline lookahead`).
    k: int = 6                  # candidate moves per decision
    sims: int = 16              # imagined continuations per candidate
    threshold: float = 1.01     # search only when the top move's probability is below this (>1: always)
    min_prior: float = 0.005    # ignore candidates the policy gives less than this
    margin: float = 0.0         # required value gain over the policy's favourite
    #: Stand-in for opponents in imagined futures: a bot spec, several separated by commas
    #: (seat s of imagined game j gets spec (j + s) % n), "policy" for the agent's own network,
    #: or "actual" for the bot really sitting in each seat (a ceiling test: a player wouldn't know).
    opponent: str = "balanced"
    win: float = 1.0            # terminal values on the value head's scale
    loss: float = -1.0 / 3.0
    leaf_batch: int = 8192      # value-network batch size for leaves
    #: Only search decisions in these game phases (None = all), e.g. ("MoveRobber", "Discard").
    phases: tuple[str, ...] | None = None
    #: "turn": play every candidate to the same point (the agent finishes its turn with its
    #: own policy, the opponents play, scored at its next decision after theirs).
    #: "decision": score at the agent's very next decision (cheaper, but a move that keeps the
    #: turn going is then scored earlier in the game than "end turn").
    horizon: str = "turn"
    max_own: int = 40           # turn horizon: cap on the agent's own moves per turn
    turns: int = 1              # turn horizon: score after the opponents have moved this many times
    #: Opening settlements (placed before the first roll): their own shortlist size, shortlist
    #: cutoff, number of futures and horizon (None = same as k / min_prior / sims / turns), and
    #: whether to play them through to the end of the placement phase before scoring. The roads
    #: placed with them use the normal settings: the look-ahead seldom changes those (about 2% of
    #: them, against a third of the settlements), at the same cost. (Round two's "setup" tuning
    #: variant applied these settings to the roads as well.)
    setup_k: int | None = None
    setup_sims: int | None = None
    past_setup: bool = False
    setup_min_prior: float | None = None
    setup_turns: int | None = None
    #: A separate network that scores the imagined futures (a ``GraphValueNet`` checkpoint, see
    #: ``catanbot.value``) instead of the policy's own value head. None: the policy's value head.
    value_net: str | None = None
    #: Tree search over the agent's later moves (see the module docstring): exploration weight of the
    #: priors, how much an untried move counts below the node's average, futures per candidate per wave.
    tree: bool = False
    tree_c: float = 1.0
    tree_fpu: float = 0.1
    tree_wave: int = 8
    #: Rounds of sequential halving at the root (0: every candidate gets ``sims`` futures).
    halving: int = 0

    def label(self) -> str:
        return f"k{self.k}_s{self.sims}_t{self.threshold:g}_m{self.margin:g}"

    @property
    def setup_special(self) -> bool:
        return (self.past_setup or self.setup_k is not None or self.setup_sims is not None
                or self.setup_min_prior is not None or self.setup_turns is not None)


@torch.no_grad()
def _forward(net: torch.nn.Module, obs: np.ndarray, mask: np.ndarray, device, batch: int,
             want: str) -> np.ndarray:
    """Values (``want="value"``) or argmax actions (``want="action"``) in batches.

    ``net`` is a policy, or for values also a value network (anything with a ``value(obs)`` method).
    """
    if want == "logits":
        out = np.empty((len(obs), mask.shape[1]), dtype=np.float32)
    else:
        out = np.empty(len(obs), dtype=np.float32 if want == "value" else np.int64)
    value_only = want == "value" and hasattr(net, "value")
    for i in range(0, len(obs), batch):
        o = torch.from_numpy(obs[i:i + batch]).to(device, non_blocking=True)
        if value_only:
            out[i:i + batch] = net.value(o).float().cpu().numpy()
            continue
        m = torch.from_numpy(mask[i:i + batch]).to(device, non_blocking=True)
        logits, v = net(o, m)
        res = {"value": lambda: v.float(), "action": lambda: logits.argmax(-1), "logits": lambda: logits.float()}
        out[i:i + batch] = res[want]().cpu().numpy()
    return out


def values_of(net: torch.nn.Module, obs: np.ndarray, mask: np.ndarray, device, batch: int) -> np.ndarray:
    return _forward(net, obs, mask, device, batch, "value")


_VALUE_NETS: dict[tuple[str, str], torch.nn.Module] = {}


def value_net(path: str, device) -> torch.nn.Module:
    """A separate value network, loaded once per process."""
    key = (path, str(device))
    if key not in _VALUE_NETS:
        from catanbot.model import load_policy
        _VALUE_NETS[key] = load_policy(path, device)
    return _VALUE_NETS[key]


class Lookahead:
    """Chooses actions for a batch of pending decisions of one policy."""

    def __init__(self, net: torch.nn.Module, cfg: LookaheadConfig, device, seed: int = 0) -> None:
        self.net, self.cfg, self.device = net, cfg, device
        #: Scores the imagined futures: a separate value network, or the policy's own value head.
        self.scorer = value_net(cfg.value_net, device) if cfg.value_net else net
        self.calls = 0
        self.seed = seed
        self.searched = 0
        self.changed = 0
        self.decisions = 0
        self.tree_nodes = 0
        self.tree_priors = 0

    @torch.no_grad()
    def choose(self, raw_env, env_idx: np.ndarray, logits: torch.Tensor,
               obs: np.ndarray | None = None) -> np.ndarray:
        """Actions for games ``env_idx`` whose (masked) policy logits are ``logits``.

        ``obs`` (the same rows' observations) is needed when ``cfg.phases`` or the
        opening-placement options are set. After the call, ``last_searched``,
        ``last_cands`` and ``last_q`` describe each row's search (unsearched rows:
        False, -1 and NaN).
        """
        c = self.cfg
        probs = torch.softmax(logits.float(), -1)
        actions = probs.argmax(-1).cpu().numpy().copy()
        n = len(env_idx)
        self.decisions += n
        kmax = max(c.k, c.setup_k or c.k)
        top_p, top_a = probs.topk(kmax, dim=-1)
        top_p, top_a = top_p.cpu().numpy(), top_a.cpu().numpy()
        self.last_searched = np.zeros(n, dtype=bool)
        self.last_cands = np.full((n, kmax), -1, dtype=np.int64)
        self.last_q = np.full((n, kmax), np.nan, dtype=np.float32)
        eligible = top_p[:, 0] < c.threshold
        if c.phases is not None or c.setup_special:
            if obs is None:
                raise ValueError("obs is required with cfg.phases or the opening-placement options")
            phase = obs[:, _PHASE_OFFSET:_PHASE_OFFSET + len(PHASES)].argmax(1)
        if c.phases is not None:
            eligible &= np.isin(phase, [PHASES.index(x) for x in c.phases])
        if c.setup_special:
            setup = phase == PHASES.index("SetupSettlement")
            groups = [(eligible & ~setup, c.k, c.sims, False, c.min_prior, c.turns),
                      (eligible & setup, c.setup_k or c.k, c.setup_sims or c.sims, c.past_setup,
                       c.min_prior if c.setup_min_prior is None else c.setup_min_prior, c.setup_turns or c.turns)]
        else:
            groups = [(eligible, c.k, c.sims, False, c.min_prior, c.turns)]
        for rows, k, sims, past_setup, min_prior, turns in groups:
            self._search(raw_env, env_idx, np.nonzero(rows)[0], top_p[:, :k], top_a[:, :k], sims,
                         past_setup, min_prior, turns, actions)
        return actions

    def _search(self, raw_env, env_idx: np.ndarray, sel: np.ndarray, top_p: np.ndarray, top_a: np.ndarray,
                sims: int, past_setup: bool, min_prior: float, turns: int, actions: np.ndarray) -> None:
        """Search rows ``sel`` (with at least two plausible candidates) and update ``actions``."""
        c = self.cfg
        k = top_a.shape[1]
        if len(sel) == 0:
            return
        # A move the mask rules out has probability 0 and never makes the shortlist.
        cands = np.where((top_p[sel] >= min_prior) & (top_p[sel] > 0), top_a[sel], -1)
        cands[:, 0] = top_a[sel, 0]
        # Candidates are contiguous from the left (top-k is sorted by probability).
        many = (cands >= 0).sum(1) >= 2
        sel, cands = sel[many], cands[many]
        if len(sel) == 0:
            return
        per = max(1, MAX_ROLLOUTS // (k * sims))
        parts = [self._values(raw_env, env_idx[sel[i:i + per]], cands[i:i + per], sims, past_setup, turns)
                 for i in range(0, len(sel), per)]
        q = np.concatenate([p[0] for p in parts])
        # Candidates dropped by sequential halving can't be chosen (they had fewer futures).
        best = np.where(np.concatenate([p[1] for p in parts]), q, -np.inf).argmax(1)
        gain = q[np.arange(len(sel)), best] - q[:, 0]
        switch = (best != 0) & (gain > c.margin)
        actions[sel] = np.where(switch, cands[np.arange(len(sel)), best], cands[:, 0])
        self.searched += len(sel)
        self.changed += int(switch.sum())
        self.last_searched[sel] = True
        self.last_cands[sel, :k] = cands
        self.last_q[sel, :k] = np.where(np.isfinite(q), q, np.nan)

    def _values(self, raw_env, envs: np.ndarray, cands: np.ndarray, sims: int, past_setup: bool,
                turns: int) -> tuple[np.ndarray, np.ndarray]:
        """Average score of each candidate (``-inf`` for empty slots), ``[len(envs), k]``, and which
        candidates may be chosen (all of them unless sequential halving dropped some)."""
        c = self.cfg
        k = cands.shape[1]
        self.calls += 1
        if c.tree or c.halving:
            return self._tree_values(raw_env, envs, cands, sims, past_setup, turns)
        policy_opponents = c.opponent == "policy"
        actual = c.opponent == "actual"
        stand_in = "balanced" if policy_opponents or actual else c.opponent
        args = (envs.tolist(), cands.reshape(-1).tolist(), k, sims, stand_in)
        seed = self.seed * 1_000_003 + self.calls
        if c.horizon == "turn":
            run = raw_env.rollouts(*args, seed=seed, win=c.win, loss=c.loss, max_own=c.max_own, turns=turns,
                                   past_setup=past_setup, policy_opponents=policy_opponents,
                                   actual_opponents=actual)
            # The agent (and with opponent="policy", everyone) plays on with the policy.
            while True:
                ids, p_obs, p_mask = run.pending()
                if len(ids) == 0:
                    break
                acts = _forward(self.net, p_obs, p_mask, self.device, c.leaf_batch, "action")
                run.step(ids.tolist(), acts.tolist())
            obs, mask, slot, term, count = run.leaves()
        elif c.horizon == "decision":
            if policy_opponents or actual or turns != 1 or past_setup:
                raise ValueError("the decision horizon supports none of: opponent='policy'/'actual', turns, "
                                 "past_setup")
            obs, mask, slot, term, count = raw_env.search(*args, seed=seed, win=c.win, loss=c.loss)
        else:
            raise ValueError(f"unknown horizon {c.horizon!r}")
        total = term.astype(np.float64)
        if len(slot):
            v = values_of(self.scorer, obs, mask, self.device, c.leaf_batch)
            np.add.at(total, slot, v)
        q = np.where(count > 0, total / np.maximum(count, 1), -np.inf).reshape(len(envs), k)
        return q, np.isfinite(q)

    def _tree_values(self, raw_env, envs: np.ndarray, cands: np.ndarray, sims: int, past_setup: bool,
                     turns: int) -> tuple[np.ndarray, np.ndarray]:
        """``_values`` with the tree search and/or sequential halving (``catan_core::tree``). Without
        ``tree``, every node picks the policy's favourite: the futures of the plain look-ahead."""
        c = self.cfg
        if c.horizon != "turn" or c.opponent in ("policy", "actual"):
            raise ValueError("the tree search and halving need horizon='turn' and stand-in bots as opponents")
        k = cands.shape[1]
        ts = raw_env.tree_search(envs.tolist(), cands.reshape(-1).tolist(), k, sims, c.opponent,
                                 seed=self.seed * 1_000_003 + self.calls, win=c.win, loss=c.loss, max_own=c.max_own,
                                 turns=turns, past_setup=past_setup, c_puct=c.tree_c if c.tree else 0.0,
                                 fpu=c.tree_fpu if c.tree else 1e9)
        alive = cands >= 0
        wave = max(1, c.tree_wave) if c.tree else sims
        j = 0
        for rnd in range(1 + c.halving):
            for j0 in range(j, j + sims, wave):
                ts.start(alive.reshape(-1).tolist(), j0, min(j0 + wave, j + sims))
                while True:
                    ids, p_obs, p_mask = ts.pending()
                    if len(ids) == 0:
                        break
                    ts.give_priors(ids.tolist(), _forward(self.net, p_obs, p_mask, self.device, c.leaf_batch, "logits"))
                ids, l_obs, l_mask = ts.leaves()
                if len(ids):
                    ts.backup(ids.tolist(), values_of(self.scorer, l_obs, l_mask, self.device, c.leaf_batch).tolist())
            j += sims
            total, count = ts.totals()
            q = np.where(count > 0, total / np.maximum(count, 1), -np.inf).reshape(len(envs), k)
            if rnd < c.halving:
                alive = halve(q, alive)
        nodes, _, asked = ts.stats()
        self.tree_nodes += nodes
        self.tree_priors += asked
        return q, alive

    def stats(self) -> dict:
        out = {"decisions": self.decisions, "searched": self.searched, "changed": self.changed,
               "searched_frac": self.searched / max(self.decisions, 1),
               "changed_frac": self.changed / max(self.decisions, 1)}
        if self.tree_nodes:
            out |= {"tree_nodes_per_search": self.tree_nodes / max(self.searched, 1),
                    "tree_priors_per_search": self.tree_priors / max(self.searched, 1)}
        return out


def halve(q: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """One round of sequential halving: keep the policy's favourite (column 0) and the best of the other
    candidates still in, so that half of them stay (at least two)."""
    n = alive.sum(1)
    others = np.where(alive, q, -np.inf)
    others[:, 0] = -np.inf
    order = np.argsort(-others, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(len(q))[:, None], order] = np.arange(q.shape[1])
    keep = np.maximum(2, -(-n // 2)) - 1
    out = alive & (rank < keep[:, None])
    out[:, 0] = alive[:, 0]
    return out
