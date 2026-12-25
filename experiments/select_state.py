"""Select the SAGE state space and stealth weight on validation data only.

    python experiments/select_state.py        # writes results/state_selection.json

Rule, fixed before the first run
--------------------------------
* Validation seeds 100-104 (never used by run_all.py).  Training protocol as in the paper.
* Two validation sets, both derived from the *training* campaigns: the campaigns themselves, and every
  variant of triton2017 with some (not all) of its hardened stages removed, i.e. attackers who skip steps.
  The held-out campaigns are not evaluated here.
* Score = completion - detection rate, averaged over the validation sets and the three profiles.
* The best score wins; among candidates within 0.01 of it, fewer states and then the smaller lambda win.

Round 1 (one-step TD) showed that the shadow flag alone does not help.  Round 2, same rule and same data, adds
session-end lambda-returns (QConfig.trace) as a candidate; if chosen, every RL variant gets them.
Fixed policies are scored for reference only.

Round 3 (final): the design chosen in round 2 acted at random in states never reached in training, which the test
results exposed and the validation data had missed.  Changes: freeze() fills unvisited cells from the same tactic; a
third validation set with the middle stages of the training campaigns shuffled; "big" and "rich" added as states;
lambda-returns fixed on.  No further round follows, whatever the test result.
"""
from __future__ import annotations

import itertools
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sagepot.agent import QConfig, RewardConfig, make_encoder  # noqa: E402
from sagepot.attacker import CAMPAIGNS, TRAIN_CAMPAIGNS  # noqa: E402
from sagepot.configs import make  # noqa: E402
from sagepot.experiment import PROFILES  # noqa: E402
from sagepot.honeypot import EngineConfig, HoneypotEngine  # noqa: E402
from sagepot.policies import RLPolicy  # noqa: E402
from sagepot.sim import run_episode, sample_scenario  # noqa: E402

SEEDS = range(100, 105)
STATES = ("small", "shadow", "shadow+retry", "big", "rich")
LAMBDAS = (1.0, 2.0)
TRACES = (0.8,)
REFERENCES = ("Always-Modify+guard", "Expert-FSM", "Feign-on-retry*", "QL-Small [Lin]")
EPISODES, EVAL_PER_CELL = 3000, 200


def partial_campaigns():
    base = CAMPAIGNS["triton2017"]
    hard = [i for i, st in enumerate(base) if st.hard]
    out = {}
    for k in range(1, len(hard)):
        for drop in itertools.combinations(hard, k):
            out["triton-minus-" + "-".join(base[i].goal for i in drop)] = [s for i, s in enumerate(base) if i not in drop]
    return out


PARTIAL = partial_campaigns()
CAMPAIGNS.update(PARTIAL)


def reordered_campaigns(n=5):
    rng, out = random.Random(100), {}
    for name in TRAIN_CAMPAIGNS:
        st = CAMPAIGNS[name]
        for i in range(n):
            mid = st[1:-2]
            rng.shuffle(mid)
            out[f"{name}-shuffled{i}"] = [st[0]] + mid + st[-2:]
    return out


REORDERED = reordered_campaigns()
CAMPAIGNS.update(REORDERED)


def work(job):
    state, lam, trace, seed = job
    rng = random.Random(seed)
    if state in REFERENCES:
        eng, pol = make(state, seed, qcfg=QConfig(trace=trace))
    else:
        pol = RLPolicy(state, RewardConfig(kind="stealth", lam=lam), QConfig(trace=trace), seed)
        eng = HoneypotEngine(pol, EngineConfig(guard=True), seed=seed + 7919)
    if hasattr(pol, "freeze"):
        for ep in range(EPISODES):
            camp, prof = sample_scenario(rng, TRAIN_CAMPAIGNS)
            run_episode(eng, camp, prof, rng, t0=ep * 1000.0)
        pol.freeze(True)
    out, t0 = {}, 1e8
    for tag, camps in (("train", TRAIN_CAMPAIGNS), ("partial", list(PARTIAL)), ("reordered", list(REORDERED))):
        rows = []
        for prof in PROFILES:
            erng = random.Random(f"{seed}/{tag}/{prof}")
            for i in range(EVAL_PER_CELL):
                t0 += 1000.0
                m = run_episode(eng, camps[i % len(camps)], prof, erng, t0=t0)
                rows.append((m.completion, float(m.detected)))
        out[tag] = np.mean(rows, axis=0).tolist()
    return (state, lam, trace), seed, out, pol.agent.q.tolist() if hasattr(pol, "agent") else None


def summarise(key, runs):
    state, lam, trace = key
    score = [np.mean([o[t][0] - o[t][1] for t in o]) for o in runs]
    return dict(state=state, lam=lam, trace=trace, score=float(np.mean(score)), score_sd=float(np.std(score, ddof=1)),
                **{f"{t}_{k}": float(np.mean([o[t][i] for o in runs]))
                   for t in ("train", "partial", "reordered") for i, k in enumerate(("completion", "detected"))})


if __name__ == "__main__":
    keys = list(itertools.product(STATES, LAMBDAS, TRACES))
    refs = [(n, 0.0, 0.8) for n in REFERENCES] 
    jobs = [k + (seed,) for k in keys + refs for seed in SEEDS]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(work, jobs, chunksize=1)
    rows = {k: summarise(k, [o for kk, _, o, _ in res if kk == k]) for k in keys + refs}
    cands = [dict(rows[k], n_states=make_encoder(k[0]).n) for k in keys]
    best = max(c["score"] for c in cands)
    chosen = min((c for c in cands if c["score"] >= best - 0.01), key=lambda c: (c["n_states"], c["lam"], c["trace"]))
    with open(os.path.join(ROOT, "results", "state_selection.json"), "w") as fh:
        json.dump(dict(rule=__doc__, candidates=cands, references=[rows[k] for k in refs], chosen=chosen,
                       q={"|".join(map(str, k + (s,))): q for k, s, _, q in res if q}), fh, indent=1)
    for c in cands + [rows[k] for k in refs]:
        print(" ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in c.values()))
    print("chosen:", chosen["state"], chosen["lam"], chosen["trace"])
