"""Extra generalisation check on campaigns generated after the design was frozen.

    python experiments/fresh_campaigns.py     # needs results/raw/, writes results/fresh_campaigns.json

The two held-out campaigns were looked at while diagnosing the 12-state agent (2026-12-23), so they are no longer
an untouched test set.  This script draws 20 random campaigns (fixed seed) and scores the frozen policies on them.
Seed 20261223 was used once, on the round-2 design; the final design is scored on the new seed 20261224.
"""
from __future__ import annotations

import json
import os
import pickle
import random
import sys
from multiprocessing import Pool

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from run_all import _fname  # noqa: E402
from sagepot.attacker import CAMPAIGNS  # noqa: E402
from sagepot.configs import make  # noqa: E402
from sagepot.experiment import PROFILES  # noqa: E402
from sagepot.sim import run_episode  # noqa: E402

NAMES = ("SAGE", "SAGE-Small", "SAGE w/o guard", "QL-Small [Lin]", "QL-Big [Lin]", "Expert-FSM", "Always-Modify+guard")
N_CAMPAIGNS, EVAL_PER_PROFILE = 20, 200


def generate():
    rng = random.Random(20261224)
    pool = {s.goal: s for c in CAMPAIGNS.values() for s in c}
    recon = [g for g in pool if g not in ("probe", "impair_pump", "overflow") and not pool[g].hard]
    hard = [g for g in pool if pool[g].hard and g != "setpoint_impact"]
    out = {}
    for i in range(N_CAMPAIGNS):
        mid = rng.sample(hard, rng.randint(1, 4))
        goals = ["probe"] + rng.sample(recon, rng.randint(2, 4)) + mid + ["impair_pump"]
        goals.append("overflow" if "sis_off" in mid else "setpoint_impact")   # the SIS blocks an overflow
        out[f"fresh{i:02d}"] = [pool[g] for g in goals]
    return out


FRESH = generate()
CAMPAIGNS.update(FRESH)


def work(job):
    name, seed = job
    eng, pol = make(name, seed)
    if hasattr(pol, "agent"):
        with open(_fname(os.path.join(ROOT, "results", "raw"), "core", name, seed), "rb") as fh:
            pol.agent.q = pickle.load(fh)["q"].copy()
        pol.freeze(True)
    rows, t0 = [], 1e8
    for prof in PROFILES:
        rng = random.Random(f"{seed}/{prof}")
        for i in range(EVAL_PER_PROFILE):
            t0 += 1000.0
            m = run_episode(eng, f"fresh{i % N_CAMPAIGNS:02d}", prof, rng, t0=t0)
            rows.append((m.completion, float(m.detected)))
    return name, np.mean(rows, axis=0).tolist()


if __name__ == "__main__":
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(work, [(n, s) for n in NAMES for s in range(10)], chunksize=1)
    out = {}
    ref = np.array([v for n, v in res if n == "SAGE"])
    for n in NAMES:
        x = np.array([v for m, v in res if m == n])
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(0, ddof=1) / np.sqrt(len(x))
        p = [None, None] if n == "SAGE" else [float(stats.ttest_ind(ref[:, k], x[:, k], equal_var=False).pvalue) for k in (0, 1)]
        out[n] = dict(completion=[float(x[:, 0].mean()), float(h[0])], detected=[float(x[:, 1].mean()), float(h[1])],
                      p_completion=p[0], p_detected=p[1])
        print(f"{n:20s} completion {100*x[:,0].mean():.1f}+-{100*h[0]:.1f}  detection {100*x[:,1].mean():.1f}+-{100*h[1]:.1f}  p={p}")
    with open(os.path.join(ROOT, "results", "fresh_campaigns.json"), "w") as fh:
        json.dump(dict(campaigns={k: [s.goal for s in v] for k, v in FRESH.items()}, results=out), fh, indent=1)
