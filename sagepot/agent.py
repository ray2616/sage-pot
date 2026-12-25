"""Tabular Q-learning agents, state encoders, rewards and Progressive State Expansion.

Variants
--------
* ``small``   : s = tactic                                       (Lin et al., small-state)
* ``big``     : s = (tactic, fc_class)                           (Lin et al., big-state)
* ``rich``    : s = (tactic, fc_class, retry, attacker_pace)
* ``shadow``  : s = (tactic, shadow_active)  -- once a shadow twin is active every write
                succeeds, so without this bit the agent cannot learn which tactics need Modify
* ``shadow+retry`` : s = (tactic, shadow_active, retry)
* PSE         : progressive state expansion -- learn on ``small`` first, then expand
                to a richer space warm-starting every refined cell from its parent
                tactic cell Q(t, a) (curriculum / transfer; future work of Lin et al.).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from . import mitre as M
from .proxy import N_FC_CLASSES

N_EXPOSURE_BINS = 3


def exposure_bin(e: float) -> int:
    return 0 if e < 0.2 else (1 if e < 0.5 else 2)


# ------------------------------- encoders --------------------------------- #
PACE_THRESHOLD = 1.5   # s; slow, deliberate operators vs. automated tools


def pace_bin(pace: float) -> int:
    return int(pace >= PACE_THRESHOLD)


FEATURE_SIZES = {"tactic": M.N_TACTICS, "fcc": N_FC_CLASSES, "exp": N_EXPOSURE_BINS, "retry": 2, "pace": 2,
                 "shadow": 2}


class FactoredEncoder:
    """Mixed-radix encoding of a tuple of discrete features; ``tactic`` is always the
    most significant digit so ``parent(s)`` (the tactic cell) is a single division."""

    def __init__(self, name: str, features):
        assert features[0] == "tactic"
        self.name, self.features = name, tuple(features)
        self.sizes = [FEATURE_SIZES[f] for f in self.features]
        self.n = int(np.prod(self.sizes))
        self._below_tactic = self.n // M.N_TACTICS

    def encode(self, tactic: int, fcc: int = 0, ebin: int = 0, retry: int = 0, pace: int = 0,
               shadow: int = 0) -> int:
        vals = {"tactic": tactic - 1, "fcc": fcc, "exp": ebin, "retry": int(retry), "pace": pace,
                "shadow": int(shadow)}
        s = 0
        for f, size in zip(self.features, self.sizes):
            s = s * size + vals[f]
        return s

    def parent(self, s: int) -> int:
        return s // self._below_tactic


STATE_SPACES = {
    "small": ("tactic",),                                   # Lin et al. small-state
    "shadow": ("tactic", "shadow"),                         # + is the attacker already served by a shadow twin?
    "shadow+retry": ("tactic", "shadow", "retry"),          # + attacker retry flag
    "big": ("tactic", "fcc"),                               # Lin et al. big-state
    "rich": ("tactic", "fcc", "retry", "pace"),             # + attacker retry flag and tempo (SAGE default)
    "rich+exp": ("tactic", "fcc", "exp", "retry", "pace"),  # + self-estimated exposure
}


def make_encoder(name: str) -> FactoredEncoder:
    return FactoredEncoder(name, STATE_SPACES[name])


# ------------------------------- Q agent ---------------------------------- #
@dataclass
class QConfig:
    alpha: float = 0.1
    gamma: float = 0.9
    eps0: float = 1.0
    eps_min: float = 0.02
    eps_decay: float = 0.997          # per episode
    td_adaptive: bool = False         # TD-error driven alpha schedule (base paper Sec. VI-D)
    visit_decay: float = 0.6          # >0: per-cell step size max(alpha_min, (1+n)^-visit_decay)
    alpha_min: float = 0.02
    trace: float = 0.8                # >0: session-end lambda-returns (Peng's Q(lambda)); 0 = one-step TD


class QAgent:
    def __init__(self, n_states: int, cfg: QConfig, seed: int = 0):
        self.cfg = cfg
        self.q = np.zeros((n_states, M.N_ACTIONS))
        self.visits = np.zeros((n_states, M.N_ACTIONS), dtype=np.int64)
        self.eps = cfg.eps0
        self.alpha = cfg.alpha
        self.rng = random.Random(seed)
        self.td_hist = []
        self._steps = []              # transitions of the running session (trace > 0)
        self.greedy = False           # deployment mode (eps = 0, no updates)

    def act(self, s: int, mask=None) -> int:
        allowed = [a for a in range(M.N_ACTIONS) if mask is None or mask[a]]
        if not self.greedy and self.rng.random() < self.eps:
            return allowed[self.rng.randrange(len(allowed))]
        row = self.q[s][allowed]
        best = np.flatnonzero(row == row.max())
        return allowed[int(best[self.rng.randrange(len(best))])]

    def update(self, s: int, a: int, r: float, s2: Optional[int], done: bool):
        if self.greedy:
            return
        done = done or s2 is None
        if self.cfg.trace <= 0:
            self._apply(s, a, r if done else r + self.cfg.gamma * self.q[s2].max())
            return
        # A write is judged by the attacker's *later* verification read, so its pay-off arrives several
        # requests after the action; lambda-returns carry it back past the intermediate states.
        self._steps.append((s, a, r, s2))
        if done:
            g = 0.0
            for s, a, r, s2 in reversed(self._steps):
                if s2 is None:
                    g = r
                else:
                    g = r + self.cfg.gamma * ((1 - self.cfg.trace) * self.q[s2].max() + self.cfg.trace * g)
                self._apply(s, a, g)
            self._steps = []

    def _apply(self, s: int, a: int, target: float):
        td = target - self.q[s, a]
        if self.cfg.visit_decay > 0:
            step = max(self.cfg.alpha_min, (1.0 + self.visits[s, a]) ** -self.cfg.visit_decay)
        else:
            step = self.alpha
        self.q[s, a] += step * td
        self.visits[s, a] += 1
        if self.cfg.td_adaptive:
            self.td_hist.append(abs(td))

    def fill_unvisited(self, parent: Callable[[int], int]) -> int:
        """Give every never-visited, still all-zero cell the values of the most-visited cell with the same tactic,
        so a deployed policy never picks at random in a state that training did not reach."""
        seen = self.visits.sum(1)
        filled = 0
        for s in np.flatnonzero(seen == 0):
            sib = [k for k in range(len(seen)) if parent(k) == parent(s) and seen[k] > 0]
            if sib and not self.q[s].any():
                self.q[s] = self.q[max(sib, key=lambda k: seen[k])]
                filled += 1
        return filled

    def end_episode(self):
        self.eps = max(self.cfg.eps_min, self.eps * self.cfg.eps_decay)
        if self.cfg.td_adaptive and len(self.td_hist) >= 200:
            recent = np.mean(self.td_hist[-100:])
            older = np.mean(self.td_hist[-200:-100])
            if recent < older:                      # policy stabilising -> shrink step
                self.alpha = max(0.01, self.alpha * 0.8)
            self.td_hist = self.td_hist[-200:]


# ------------------------------- rewards ---------------------------------- #
def base_reward(t_prev: int, t_new: int) -> float:
    """Reward shaping of Lin et al. (Algorithm 1)."""
    if t_new == M.IMPACT and t_prev != M.IMPACT:
        return M.N_TACTICS + 1
    if t_new > t_prev:
        return float(t_new)
    return 1.0


DISCONNECT_PENALTY = -5.0


@dataclass
class RewardConfig:
    kind: str = "base"            # 'base' (Lin et al.) | 'stealth' (SAIR, ours)
    lam: float = 1.0              # weight of the exposure penalty
    exposure_scale: float = 10.0
    novelty: float = 2.0          # new ATT&CK technique observed in the session
    progress: float = 1.0         # attacker's next request is not a retry
    artifact: float = 3.0         # attacker payload (program block) captured
    sustain: float = 0.25         # per-step engagement reward on revisited tactics
