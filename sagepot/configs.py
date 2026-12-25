"""Named honeypot configurations evaluated in the paper."""
from __future__ import annotations

from dataclasses import replace

from . import mitre as M
from .agent import QConfig, RewardConfig
from .honeypot import EngineConfig, HoneypotEngine
from .mapper import RuleMapper
from .policies import ExpertFSMPolicy, FeignOnRetryPolicy, FixedPolicy, RandomPolicy, RLPolicy

PSE_SWITCH = 300
SAGE_STATE = "rich"              # selected on validation data by experiments/select_state.py


def make(name: str, seed: int, lam: float = 1.0, qcfg: QConfig = None, inherit_retry: bool = True):
    """Return (engine, policy) for a configuration name.  All learning agents share
    the same tabular learner (QConfig) so differences stem from state, reward and
    deception mechanics only."""
    q = qcfg or QConfig()
    naive = EngineConfig(guard=False)
    guard = EngineConfig(guard=True)
    sair = RewardConfig(kind="stealth", lam=lam)
    base = RewardConfig(kind="base")
    table = {
        # ---------------- baselines ----------------
        "Static0": (lambda: FixedPolicy(), EngineConfig(profile="static0")),
        "Static1": (lambda: FixedPolicy(M.A_ALLOW), naive),
        "Random": (lambda: RandomPolicy(seed), naive),
        "QL-Small [Lin]": (lambda: RLPolicy("small", base, q, seed), naive),
        "QL-Big [Lin]": (lambda: RLPolicy("big", base, q, seed), naive),
        "Expert-FSM": (lambda: ExpertFSMPolicy(), guard),
        # ---------------- proposed -----------------
        "SAGE": (lambda: RLPolicy(SAGE_STATE, sair, q, seed), guard),
        # ---------------- ablations ----------------
        "SAGE w/o guard": (lambda: RLPolicy(SAGE_STATE, sair, q, seed), naive),
        "SAGE w/o SAIR": (lambda: RLPolicy(SAGE_STATE, base, q, seed), guard),
        "SAGE w/o traces": (lambda: RLPolicy(SAGE_STATE, sair, replace(q, trace=0.0), seed), guard),
        "Always-Modify+guard": (lambda: FixedPolicy(M.A_MODIFY), guard),
        "Feign-on-retry*": (lambda: FeignOnRetryPolicy(), guard),
        # ---------------- state-space study --------
        "SAGE-Small": (lambda: RLPolicy("small", sair, q, seed), guard),
        "SAGE-Big": (lambda: RLPolicy("big", sair, q, seed), guard),
        "SAGE-Shadow": (lambda: RLPolicy("shadow+retry", sair, q, seed), guard),
        "SAGE-Rich+PSE": (lambda: RLPolicy("rich", sair, q, seed, pse_switch=PSE_SWITCH), guard),
    }
    mk, cfg = table[name]
    pol = mk()
    return HoneypotEngine(pol, cfg, seed=seed + 7919, mapper=RuleMapper(inherit_retry)), pol


MAIN = ["Static0", "Static1", "Random", "QL-Small [Lin]", "QL-Big [Lin]", "Expert-FSM", "SAGE"]
ABLATION = ["SAGE", "SAGE w/o guard", "SAGE w/o SAIR", "SAGE w/o traces", "Always-Modify+guard", "Feign-on-retry*"]
STATE_STUDY = ["SAGE", "SAGE-Small", "SAGE-Shadow", "SAGE-Big", "SAGE-Rich+PSE"]
