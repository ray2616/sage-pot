"""In-process discrete-event driver: runs an Adversary against a HoneypotEngine.

Both sides exchange genuine Modbus/TCP ADUs; time is virtual so thousands of
sessions (with multi-second deception delays) run in seconds.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import mitre as M
from . import modbus as mb
from .attacker import PROFILES, Adversary, sample_profile
from .honeypot import EngineConfig, HoneypotEngine

TIMEOUT = 1.0


@dataclass
class EpisodeMetrics:
    campaign: str
    profile: str
    exit_reason: str
    detected: bool
    max_tactic: int            # T_L as observed by the defender's mapper
    max_true_tactic: int       # ground truth from the attacker
    reached_impact: bool
    n_requests: int            # N_P
    duration: float            # virtual seconds
    completion: float          # stages completed / total
    n_techniques: int          # unique true techniques exercised (intel yield)
    mapper_correct: int
    suspicion: float
    exposure: float
    feigned: int
    first_action: int = -1
    actions: List[int] = field(default_factory=list)
    tactics: List[int] = field(default_factory=list)
    cues: Dict[str, float] = field(default_factory=dict)


def run_episode(engine: HoneypotEngine, campaign: str, profile_name: str, rng: random.Random,
                perturb: bool = True, suspicion_scale: float = 1.0, t0: float = 0.0,
                keep_trace: bool = False) -> EpisodeMetrics:
    prof = sample_profile(PROFILES[profile_name], rng, suspicion_scale)
    adv = Adversary(campaign, prof, rng, perturb=perturb)
    sess = engine.new_session(t0)
    now = t0
    gen = adv.run()
    tid = 0
    actions, tactics = [], []
    correct = feigned = 0
    try:
        op = next(gen)
        while True:
            now += op.think
            tid = (tid + 1) & 0xFFFF
            adu = mb.build_adu(tid, op.unit, op.pdu)
            out, latency, info = engine.handle(sess, adu, now)
            actions.append(info.action)
            tactics.append(info.tactic)
            correct += int(info.tactic == op.tactic)
            feigned += int(info.feigned)
            if out is None:
                rtt, resp = TIMEOUT, None
            else:
                rtt, resp = latency, mb.parse_adu(out)[2]
            now += rtt
            op = gen.send((resp, rtt))
    except StopIteration as stop:
        res = stop.value
    engine.end_session(sess)
    return EpisodeMetrics(
        campaign=campaign, profile=profile_name, exit_reason=res.exit_reason, detected=res.detected,
        max_tactic=sess.ctx.max_tactic, max_true_tactic=res.max_true_tactic,
        reached_impact=res.max_true_tactic >= M.IMPACT, n_requests=res.n_requests,
        duration=now - t0, completion=res.stages_completed / max(1, res.stages_total),
        n_techniques=len(res.techniques), mapper_correct=correct, suspicion=res.suspicion,
        exposure=sess.exposure, feigned=feigned, first_action=actions[0] if actions else -1,
        actions=actions if keep_trace else [], tactics=tactics if keep_trace else [],
        cues=dict(res.cues),
    )


DEFAULT_MIX = {"scripted": 0.4, "opportunistic": 0.3, "apt": 0.3}


def sample_scenario(rng: random.Random, campaigns: Sequence[str], mix: Dict[str, float] = None):
    mix = mix or DEFAULT_MIX
    camp = rng.choice(list(campaigns))
    names, w = zip(*mix.items())
    prof = rng.choices(names, weights=w)[0]
    return camp, prof


def metrics_to_arrays(eps: List[EpisodeMetrics]) -> Dict[str, np.ndarray]:
    keys = ["max_tactic", "max_true_tactic", "n_requests", "duration", "completion",
            "n_techniques", "suspicion", "exposure", "feigned", "mapper_correct"]
    out = {k: np.array([getattr(e, k) for e in eps], dtype=float) for k in keys}
    out["detected"] = np.array([e.detected for e in eps], dtype=float)
    out["reached_impact"] = np.array([e.reached_impact for e in eps], dtype=float)
    out["completed"] = np.array([e.exit_reason == "completed" for e in eps], dtype=float)
    return out
