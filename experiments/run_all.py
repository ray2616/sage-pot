"""Run every experiment of the paper and store raw results in results/raw/.

    python experiments/run_all.py              # full run (~10-15 min on 12 cores)
    python experiments/run_all.py --quick      # smoke run (few seeds / episodes)

Experiments
-----------
E1  main comparison (RQ1)             MAIN configs            x 10 seeds
E2  ablation (RQ2)                    ABLATION configs        x 10 seeds
E3  state-space study (RQ3)           STATE_STUDY configs     x 10 seeds
E4  attacker-sophistication shift     (scale_eval of E1-E3)
E5  stealth weight lambda             SAGE, lambda grid       x 5 seeds
E6  scripted-only training (as [Lin]) QL-Small[Lin], SAGE     x 5 seeds
E7  index-reward exploitability       context-free mapper     x 5 seeds
E8  base-paper hyper-parameters       QL-Small[Lin] orig. hp  x 5 seeds
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sagepot.agent import QConfig  # noqa: E402
from sagepot.configs import ABLATION, MAIN, STATE_STUDY  # noqa: E402
from sagepot.experiment import run_config  # noqa: E402

SCALES = (0.5, 1.0, 1.5, 2.0, 3.0)
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
ORIG_HP = QConfig(alpha=1e-4, gamma=0.90, eps0=0.8, eps_min=0.01, eps_decay=0.95, visit_decay=0.0, trace=0.0)


def jobs(quick: bool):
    seeds10 = range(2 if quick else 10)
    seeds5 = range(2 if quick else 5)
    ep = 400 if quick else 3000
    ev = 30 if quick else 200
    J = []
    for name in dict.fromkeys(MAIN + ABLATION + STATE_STUDY):
        for s in seeds10:
            J.append(("core", name, s, dict(episodes=ep, eval_per_cell=ev, eval_scales=SCALES)))
    for lam in LAMBDAS:
        if lam == 1.0:
            continue
        for s in seeds5:
            J.append((f"lambda{lam}", "SAGE", s, dict(episodes=ep, eval_per_cell=ev, lam=lam)))
    for name in ("QL-Small [Lin]", "SAGE"):
        for s in seeds5:
            J.append(("scriptedonly", name, s, dict(episodes=ep, eval_per_cell=ev,
                                                     mix={"scripted": 1.0})))
            J.append(("ctxfree", name, s, dict(episodes=ep, eval_per_cell=ev, inherit_retry=False)))
    for s in seeds5:
        J.append(("orighp", "QL-Small [Lin]", s, dict(episodes=ep, eval_per_cell=ev, qcfg=ORIG_HP)))
    return J


def _fname(raw, exp, name, seed):
    safe = name.replace(" ", "_").replace("[", "").replace("]", "").replace("/", "-").replace("*", "x").replace("+", "p")
    return os.path.join(raw, f"{exp}__{safe}__{seed}.pkl")


def work(job):
    raw, exp, name, seed, kw = job
    path = _fname(raw, exp, name, seed)
    if os.path.exists(path):
        return path, 0.0
    t = time.time()
    res = run_config(name, seed, **kw)
    res["exp"] = exp
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    return path, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    raw = os.path.join(ROOT, "results", "raw_quick" if args.quick else "raw")
    os.makedirs(raw, exist_ok=True)
    J = [(raw,) + j for j in jobs(args.quick)]
    print(f"{len(J)} jobs on {args.procs} processes -> {raw}", flush=True)
    t0 = time.time()
    with Pool(args.procs) as pool:
        for i, (path, dt) in enumerate(pool.imap_unordered(work, J), 1):
            if i % 10 == 0 or i == len(J):
                print(f"[{i}/{len(J)}] {os.path.basename(path)} ({dt:.0f}s)  elapsed {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)
