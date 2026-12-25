"""Training / evaluation protocol for one (configuration, seed) pair."""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import mitre as M
from .attacker import TRAIN_CAMPAIGNS, UNSEEN_CAMPAIGNS
from .configs import make
from .sim import run_episode, sample_scenario

SERIES = ["max_tactic", "max_true_tactic", "n_requests", "duration", "completion", "n_techniques",
          "detected", "reached_impact", "exposure", "mapper_acc", "first_block"]
PROFILES = ("scripted", "opportunistic", "apt")


def _row(m) -> Dict[str, float]:
    return dict(max_tactic=m.max_tactic, max_true_tactic=m.max_true_tactic, n_requests=m.n_requests,
                duration=m.duration, completion=m.completion, n_techniques=m.n_techniques,
                detected=float(m.detected), reached_impact=float(m.reached_impact), exposure=m.exposure,
                mapper_acc=m.mapper_correct / max(1, m.n_requests),
                first_block=float(m.first_action == M.A_BLOCK))


def _mean_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in SERIES}


def run_config(name: str, seed: int, episodes: int = 3000, eval_per_cell: int = 200,
               lam: float = 1.0, suspicion_scale: float = 1.0, mix: Optional[Dict[str, float]] = None,
               train_campaigns: Sequence[str] = TRAIN_CAMPAIGNS, inherit_retry: bool = True,
               eval_scales: Sequence[float] = (), qcfg=None) -> Dict:
    """1) online training over ``episodes`` sessions (learning curves, as in the base paper);
    2) frozen greedy evaluation per attacker profile on seen and unseen campaigns;
    3) optional robustness evaluation at other attacker suspicion scales."""
    rng = random.Random(seed)
    engine, pol = make(name, seed, lam=lam, qcfg=qcfg, inherit_retry=inherit_retry)
    curve: Dict[str, List[float]] = {k: [] for k in SERIES}
    profs = []
    for ep in range(episodes):
        camp, prof = sample_scenario(rng, train_campaigns, mix)
        m = run_episode(engine, camp, prof, rng, suspicion_scale=suspicion_scale, t0=ep * 1000.0)
        for k, v in _row(m).items():
            curve[k].append(v)
        profs.append(prof)
    out = dict(name=name, seed=seed, lam=lam, curve={k: np.asarray(v, dtype=np.float32) for k, v in curve.items()},
               profiles=np.array(profs))
    if hasattr(pol, "freeze"):
        pol.freeze(True)
        out["q"] = pol.agent.q.copy()
        out["visits"] = pol.agent.visits.copy()
        out["encoder"] = pol.enc.name
    out["eval"] = {}
    t0 = 1e8
    for set_name, camps in (("seen", list(train_campaigns)), ("unseen", UNSEEN_CAMPAIGNS)):
        for prof in PROFILES:
            erng = random.Random(1_000_003 * (seed + 1) + 17 * PROFILES.index(prof) + (set_name == "unseen"))
            rows = []
            for i in range(eval_per_cell):
                t0 += 1000.0
                rows.append(_row(run_episode(engine, camps[i % len(camps)], prof, erng,
                                             suspicion_scale=suspicion_scale, t0=t0)))
            out["eval"][f"{set_name}/{prof}"] = _mean_rows(rows)
    out["scale_eval"] = {}
    for sc in eval_scales:
        erng = random.Random(77 * (seed + 1) + int(sc * 100))
        rows = []
        camps = list(train_campaigns) + UNSEEN_CAMPAIGNS
        for i in range(eval_per_cell):
            t0 += 1000.0
            prof = ("opportunistic", "apt")[i % 2]
            rows.append(_row(run_episode(engine, camps[i % len(camps)], prof, erng, suspicion_scale=sc, t0=t0)))
        out["scale_eval"][sc] = _mean_rows(rows)
    return out
