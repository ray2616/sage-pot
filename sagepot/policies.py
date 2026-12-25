"""Deception policies: static baselines, random, expert FSM and the RL policies."""
from __future__ import annotations

import random
from typing import Optional

import numpy as np

from . import mitre as M
from . import modbus as mb
from .agent import (DISCONNECT_PENALTY, QAgent, QConfig, RewardConfig,
                    base_reward, exposure_bin, make_encoder, pace_bin)
from .proxy import FCC_INFO, FCC_PROGRAM, FCC_READ, FCC_WRITE


class FixedPolicy:
    """Always the same action (Static1 = Allow on the full-fidelity emulator)."""

    def __init__(self, action: int = M.A_ALLOW, name: Optional[str] = None):
        self.action = action
        self.name = name or f"always-{M.ACTIONS[action]}"

    def act(self, s, f, tactic):
        return self.action


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, s, f, tactic):
        return self.rng.randrange(M.N_ACTIONS)


class ExpertFSMPolicy:
    """Hand-crafted rule set written with full knowledge of the emulator.

    Used as a strong non-learning reference: realistic timing everywhere,
    lure on the first identification request, feign success for a protected
    write only after the attacker has retried it, never delay fast operations.
    """
    name = "expert-fsm"

    def act(self, s, f, tactic):
        reveals_identity = f.fc_class == FCC_INFO or (f.fc == mb.FC_PROGRAM and f.sub == mb.PRG_READ_INFO)
        if reveals_identity and s.identity_shown in (None, "lure"):
            return M.A_INJECT                     # one consistent high-value persona
        if f.fc_class in (FCC_WRITE, FCC_PROGRAM) and tactic >= M.PER and f.retry:
            return M.A_MODIFY
        return M.A_JITTER


class FeignOnRetryPolicy:
    """Analytic heuristic derived *from knowledge of the adversary model*: answer
    honestly the first time a protected manipulation is attempted, feign success
    (Modify, consistency guard) when the attacker retries it.  Used as an
    informed upper reference, not as a deployable baseline."""
    name = "feign-on-retry"
    HARD = {M.PER, M.PRIV, M.EVA, M.IRF, M.IMP}

    def act(self, s, f, tactic):
        if f.fc_class in (FCC_WRITE, FCC_PROGRAM) and not f.retry and tactic in self.HARD:
            return M.A_ALLOW
        return M.A_MODIFY


class RLPolicy:
    """Tabular Q-learning deception policy (Algorithm 1 + our extensions)."""

    def __init__(self, state: str = "small", reward: RewardConfig = None, qcfg: QConfig = None,
                 seed: int = 0, pse_switch: int = 0, name: Optional[str] = None):
        self.reward = reward or RewardConfig()
        self.qcfg = qcfg or QConfig()
        self.final_state = state
        self.pse_switch = pse_switch            # >0 => progressive state expansion
        start = "small" if pse_switch > 0 else state
        self.enc = make_encoder(start)
        self.agent = QAgent(self.enc.n, self.qcfg, seed)
        self.name = name or f"rl-{state}-{self.reward.kind}"
        self.episode = 0
        self._pending = None

    # -------------------- progressive state expansion ------------------- #
    def _maybe_expand(self):
        if self.pse_switch and self.enc.name == "small" and self.episode >= self.pse_switch:
            new_enc = make_encoder(self.final_state)
            q_small, v_small = self.agent.q, self.agent.visits
            q_new = np.zeros((new_enc.n, M.N_ACTIONS))
            for s in range(new_enc.n):
                q_new[s] = q_small[new_enc.parent(s)]       # warm start from tactic cell
            self.agent.q = q_new
            self.agent.visits = np.zeros_like(q_new, dtype=np.int64)
            self.enc = new_enc

    # ----------------------------- engine hooks -------------------------- #
    def begin_session(self, s):
        self._maybe_expand()
        self._pending = None
        self._n_techs = 0
        self._visited = set()

    def _state(self, s, f, tactic):
        return self.enc.encode(tactic, f.fc_class, exposure_bin(s.exposure), f.retry, pace_bin(f.pace),
                               s.shadow_active)

    def act(self, s, f, tactic):
        state = self._state(s, f, tactic)
        novel = int(len(s.ctx.techniques) > self._n_techs)   # attacker exercised a new technique
        self._n_techs = len(s.ctx.techniques)
        first_visit = tactic not in self._visited
        self._visited.add(tactic)
        artifact = f.fc == mb.FC_PROGRAM and f.sub == mb.PRG_DOWNLOAD_BLOCK and not f.retry
        if self._pending is not None:
            ps, pa, pt, pdexp = self._pending
            r = self._reward(pt, tactic, pdexp, novel, first_visit, f.retry, artifact)
            self.agent.update(ps, pa, r, state, False)
        a = self.agent.act(state)
        self._pending = [state, a, tactic, 0.0]
        return a

    def after_response(self, s, info):
        if self._pending is not None:
            self._pending[3] = info.exposure_delta

    def _reward(self, t_prev, t_new, dexp, novel, first_visit, retry, artifact):
        if self.reward.kind == "base":                    # Lin et al., Algorithm 1
            return base_reward(t_prev, t_new)
        # Stealth-Aware Intelligence Reward (SAIR, ours)
        rc = self.reward
        if first_visit:                                   # first-visit kill-chain coverage
            r = float(M.N_TACTICS + 1 if t_new == M.IMPACT else t_new)
        else:
            r = rc.sustain
        r += rc.novelty * novel                           # new ATT&CK technique observed
        r += rc.progress * (not retry)                    # attacker moved on (did not have to retry)
        r += rc.artifact * artifact                       # captured attacker payload (logic block)
        r -= rc.lam * rc.exposure_scale * max(0.0, dexp)  # self-estimated fingerprint exposure
        return r

    def end_session(self, s):
        if self._pending is not None:
            ps, pa, pt, pdexp = self._pending
            r = DISCONNECT_PENALTY if s.ctx.max_tactic < M.IMPACT else 0.0
            if self.reward.kind == "stealth":
                r -= self.reward.lam * self.reward.exposure_scale * max(0.0, pdexp)
            self.agent.update(ps, pa, r, None, True)
        self._pending = None
        self.agent.end_episode()
        self.episode += 1

    # ------------------------------ utilities ---------------------------- #
    def freeze(self, greedy: bool = True):
        if greedy:
            self.agent.fill_unvisited(self.enc.parent)
        self.agent.greedy = greedy
