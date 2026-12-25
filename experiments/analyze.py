"""Aggregate raw results -> figures (paper/figures), tables (paper/tables, results/*.csv),
statistics (results/summary.json).

    python experiments/analyze.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import pickle
import random
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sagepot import mitre as M  # noqa: E402
from sagepot.attacker import CAMPAIGNS, TRAIN_CAMPAIGNS, UNSEEN_CAMPAIGNS  # noqa: E402
from sagepot.configs import ABLATION, MAIN, STATE_STUDY, make  # noqa: E402
from sagepot.sim import run_episode  # noqa: E402

RAW = os.path.join(ROOT, "results", "raw")
FIG = os.path.join(ROOT, "paper", "figures")
TAB = os.path.join(ROOT, "paper", "tables")
RES = os.path.join(ROOT, "results")
for d in (FIG, TAB):
    os.makedirs(d, exist_ok=True)

# fixed entity -> colour / linestyle (validated categorical palette, fixed order)
COLOR = {"SAGE": "#2a78d6", "QL-Small [Lin]": "#eb6834", "QL-Big [Lin]": "#1baf7a", "Static1": "#eda100",
         "Static0": "#e87ba4", "Expert-FSM": "#008300", "Random": "#6250d6",
         "SAGE-Small": "#eda100", "SAGE-Big": "#1baf7a", "SAGE-Shadow": "#eb6834", "SAGE-Rich+PSE": "#6250d6"}
LS = {"SAGE": "-", "QL-Small [Lin]": "--", "QL-Big [Lin]": "-.", "Static1": ":", "Static0": (0, (1, 3)),
      "Expert-FSM": (0, (5, 2, 1, 2)), "Random": (0, (3, 1)), "SAGE-Small": ":", "SAGE-Big": "-.", "SAGE-Shadow": "--",
      "SAGE-Rich+PSE": (0, (5, 2, 1, 2))}
NEUTRAL, INK, MUTED = "#9a9a94", "#262624", "#6b6b66"
PROFILES = ("scripted", "opportunistic", "apt")
PNAME = {"scripted": "Scripted", "opportunistic": "Opportunistic", "apt": "APT"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "axes.grid": True, "grid.color": "#e6e6e1", "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42,
})
COL1 = 3.5     # IEEE single column width (in)


def load():
    data = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RAW, "*.pkl"))):
        with open(f, "rb") as fh:
            r = pickle.load(fh)
        data[(r["exp"], r["name"])].append(r)
    return data


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def eval_metric(runs, key, sets=("seen",), profiles=PROFILES):
    """per-seed mean over the requested eval cells"""
    return np.array([np.mean([r["eval"][f"{s}/{p}"][key] for s in sets for p in profiles]) for r in runs])


def smooth(y, w=100):
    k = np.ones(w) / w
    return np.convolve(y, k, mode="valid")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def fmt(m, h, p=2, pct=False):
    if pct:
        return f"{100 * m:.1f}$\\pm${100 * h:.1f}"
    return f"{m:.{p}f}$\\pm${h:.{p}f}"


def latex_table(path, header, rows, caption, label, colspec=None, star=False, note=None):
    env = "table*" if star else "table"
    colspec = colspec or ("l" + "c" * (len(header) - 1))
    lines = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        lines.append("\\midrule" if r == "MID" else " & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if note:
        lines.append(f"\\\\[2pt]\\parbox{{\\linewidth}}{{\\scriptsize {note}}}")
    lines.append(f"\\end{{{env}}}")
    with open(os.path.join(TAB, path), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def write_csv(path, header, rows):
    with open(os.path.join(RES, path), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# --------------------------------------------------------------------------- #
def main():
    data = load()
    core = {name: data[("core", name)] for name in dict.fromkeys(MAIN + ABLATION + STATE_STUDY) if data[("core", name)]}
    summary = {"n_seeds": {k: len(v) for k, v in core.items()}}
    metrics = [("max_tactic", "$T_L$", 2, False), ("n_requests", "$N_P$", 1, False),
               ("duration", "Dur.(s)", 1, False), ("n_techniques", "Tech.", 2, False),
               ("completion", "Compl.(\\%)", 1, True), ("reached_impact", "Impact(\\%)", 1, True),
               ("detected", "Detect.(\\%)", 1, True)]

    # ---------------- Table: main results (seen + unseen) ----------------
    for sets, tag, cap in ((("seen",), "seen", "training campaigns"), (("unseen",), "unseen", "held-out (unseen) campaigns")):
        rows, csvrows = [], []
        for name in MAIN:
            runs = core[name]
            cells = [name.replace("[Lin]", "\\cite{lin2026}")]
            crow = [name]
            for key, _, p, pct in metrics:
                m, h = ci95(eval_metric(runs, key, sets))
                cells.append(("\\textbf{" + fmt(m, h, p, pct) + "}") if name == "SAGE" else fmt(m, h, p, pct))
                crow += [round(m, 4), round(h, 4)]
            rows.append(cells)
            csvrows.append(crow)
        latex_table(f"main_{tag}.tex", ["Honeypot"] + [m[1] for m in metrics], rows,
                    f"Frozen-policy evaluation on the {cap}, pooled over the three attacker profiles "
                    f"(mean $\\pm$ 95\\% CI over {len(core['SAGE'])} seeds).", f"tab:main_{tag}", star=True)
        write_csv(f"main_{tag}.csv", ["config"] + [x for k, *_ in metrics for x in (k, k + "_ci95")], csvrows)

    # ---------------- Table: per-profile detection & completion ----------------
    rows = []
    for name in MAIN:
        cells = [name.replace("[Lin]", "\\cite{lin2026}")]
        for prof in PROFILES:
            for key in ("completion", "detected"):
                m, h = ci95(eval_metric(core[name], key, ("seen", "unseen"), (prof,)))
                cells.append(f"{100 * m:.1f}")
        rows.append(cells)
    latex_table("per_profile.tex", ["Honeypot", "Scr.\\ C", "Scr.\\ D", "Opp.\\ C", "Opp.\\ D", "APT C", "APT D"],
                rows, "Kill-chain completion (C, \\%) and detection rate (D, \\%) per attacker profile "
                "(seen + unseen campaigns).", "tab:profile")

    # ---------------- statistics: SAGE vs every baseline ----------------
    st_rows, st = [], {}
    for other in [n for n in MAIN if n != "SAGE"] + ["Always-Modify+guard", "SAGE w/o guard", "SAGE w/o SAIR",
                                                       "SAGE w/o traces", "SAGE-Small", "SAGE-Rich+PSE"]:
        if other not in core:
            continue
        for key in ("detected", "completion", "max_tactic", "n_techniques"):
            a = eval_metric(core["SAGE"], key, ("seen", "unseen"))
            b = eval_metric(core[other], key, ("seen", "unseen"))
            t, p = stats.ttest_ind(a, b, equal_var=False)
            try:
                u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
            except ValueError:
                pu = 1.0
            sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) or 1e-9
            d = (a.mean() - b.mean()) / sd
            st[f"{other}|{key}"] = dict(sage=a.mean(), other=b.mean(), welch_p=p, mwu_p=pu, cohen_d=d)
            if key in ("detected", "completion"):
                st_rows.append([other.replace("[Lin]", "\\cite{lin2026}"), key.replace("detected", "detection"),
                                f"{100 * a.mean():.1f}", f"{100 * b.mean():.1f}",
                                f"{p:.1e}" if p < 0.001 else f"{p:.3f}", f"{d:+.2f}"])
    summary["stats"] = st
    latex_table("stats.tex", ["Baseline", "Metric", "SAGE (\\%)", "Base.\\ (\\%)", "Welch $p$", "Cohen $d$"],
                st_rows, "Significance of SAGE vs.\\ each baseline (seed-level, seen+unseen pooled).",
                "tab:stats")

    # ---------------- Table: ablation ----------------
    rows = []
    abl_rows = []
    for name in ABLATION:
        runs = core[name]
        cells = [name]
        for key, _, p, pct in metrics:
            m, h = ci95(eval_metric(runs, key, ("seen", "unseen")))
            cells.append(fmt(m, h, p, pct))
        rows.append(cells)
        abl_rows.append((name, eval_metric(runs, "completion", ("seen", "unseen")),
                         eval_metric(runs, "detected", ("seen", "unseen"))))
    latex_table("ablation.tex", ["Variant"] + [m[1] for m in metrics], rows,
                "Ablation (seen + unseen campaigns, all profiles). *Feign-on-retry is an analytic heuristic "
                "derived from knowledge of the adversary model (informed reference, not deployable).",
                "tab:ablation", star=True)

    # ---------------- Figure: learning curves (main) ----------------
    fig, axes = plt.subplots(2, 1, figsize=(COL1, 3.6), sharex=True)
    for name in ["Static0", "Static1", "QL-Small [Lin]", "QL-Big [Lin]", "Expert-FSM", "SAGE"]:
        runs = core[name]
        for ax, key, w in ((axes[0], "max_tactic", 100), (axes[1], "detected", 200)):
            Y = np.stack([smooth(r["curve"][key], w) for r in runs])
            if key == "detected":
                Y = Y * 100
            x = np.arange(Y.shape[1]) + w
            m = Y.mean(0)
            h = 1.96 * Y.std(0, ddof=1) / np.sqrt(len(runs))
            ax.plot(x, m, color=COLOR[name], ls=LS[name], lw=1.4 if name == "SAGE" else 1.1,
                    label=name.replace(" [Lin]", " [5]"))
            ax.fill_between(x, m - h, m + h, color=COLOR[name], alpha=0.15, lw=0)
    axes[0].set_ylabel("Max. tactic $T_L$ (MA-100)")
    axes[1].set_ylabel("Detection rate % (MA-200)")
    axes[1].set_xlabel("Training session (episode)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.55, 1.07), frameon=False, handlelength=2.6)
    save(fig, "learning_curves")

    # ---------------- Figure: per-profile detection bars ----------------
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    names = ["Static0", "Static1", "QL-Small [Lin]", "QL-Big [Lin]", "Expert-FSM", "SAGE"]
    wbar = 0.13
    for i, name in enumerate(names):
        ms, hs = zip(*[ci95(100 * eval_metric(core[name], "detected", ("seen", "unseen"), (p,))) for p in PROFILES])
        xs = np.arange(3) + (i - 2.5) * (wbar + 0.012)
        ax.bar(xs, ms, wbar, color=COLOR[name], label=name.replace(" [Lin]", " [5]"), edgecolor="white", lw=0.6)
        ax.errorbar(xs, ms, yerr=hs, fmt="none", ecolor=MUTED, lw=0.6, capsize=1.2)
    ax.set_xticks(range(3), [PNAME[p] for p in PROFILES])
    ax.set_ylabel("Detection rate (%)")
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "detection_by_profile")

    # ---------------- Figure: ablation (completion vs detection scatter) ----------------
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    for name, c, d in abl_rows:
        col = COLOR["SAGE"] if name == "SAGE" else NEUTRAL
        mc, hc = ci95(100 * c)
        md, hd = ci95(100 * d)
        ax.errorbar(md, mc, xerr=hd, yerr=hc, fmt="o", color=col, ms=5, lw=0.8, capsize=1.5,
                    mec="white", mew=0.8)
        off = {"SAGE": (-5, 5), "SAGE w/o traces": (5, -9), "SAGE w/o SAIR": (6, -10), "Always-Modify+guard": (6, 4), "Feign-on-retry*": (-4, 6)}.get(name, (5, 3))
        ax.annotate(name, (md, mc), textcoords="offset points", xytext=off, fontsize=6.5, color=INK,
                    ha="right" if name in ("Feign-on-retry*", "SAGE") else "left")
    for name in ("QL-Small [Lin]", "QL-Big [Lin]", "Static1", "Expert-FSM"):
        c = eval_metric(core[name], "completion", ("seen", "unseen"))
        d = eval_metric(core[name], "detected", ("seen", "unseen"))
        ax.plot(100 * d.mean(), 100 * c.mean(), "s", color=COLOR[name], ms=5, mec="white", mew=0.8)
        ax.annotate(name.replace(" [Lin]", " [5]"), (100 * d.mean(), 100 * c.mean()),
                    textcoords="offset points", xytext=(5, -8), fontsize=6.5, color=INK)
    ax.set_xlabel("Detection rate (%)  $\\leftarrow$ better")
    ax.set_ylabel("Kill-chain completion (%)")
    save(fig, "ablation_tradeoff")

    # ---------------- Figure: robustness to attacker sophistication ----------------
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    for name in ["Static1", "QL-Small [Lin]", "QL-Big [Lin]", "Expert-FSM", "SAGE"]:
        runs = core[name]
        scales = sorted(runs[0]["scale_eval"])
        Y = np.array([[100 * r["scale_eval"][s]["detected"] for s in scales] for r in runs])
        m = Y.mean(0)
        h = 1.96 * Y.std(0, ddof=1) / np.sqrt(len(runs))
        ax.plot(scales, m, color=COLOR[name], ls=LS[name], marker="o", ms=3.5, lw=1.1,
                label=name.replace(" [Lin]", " [5]"))
        ax.fill_between(scales, m - h, m + h, color=COLOR[name], alpha=0.12, lw=0)
    ax.set_xlabel("Attacker suspicion sensitivity (multiplier $\\kappa$)")
    ax.set_ylabel("Detection rate (%)")
    ax.legend(frameon=False, ncol=2)
    save(fig, "robustness_scale")
    rob = {}
    for name in ["Static1", "QL-Small [Lin]", "QL-Big [Lin]", "Expert-FSM", "SAGE", "Always-Modify+guard"]:
        runs = core[name]
        rob[name] = {str(s): float(np.mean([r["scale_eval"][s]["detected"] for r in runs])) for s in sorted(runs[0]["scale_eval"])}
        rob[name + "|completion"] = {str(s): float(np.mean([r["scale_eval"][s]["completion"] for r in runs])) for s in sorted(runs[0]["scale_eval"])}
    summary["robustness"] = rob

    # ---------------- Figure + table: state-space study ----------------
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    st_rows = []
    for name in STATE_STUDY:
        runs = core[name]
        Y = np.stack([smooth(r["curve"]["completion"], 150) for r in runs]) * 100
        x = np.arange(Y.shape[1]) + 150
        ax.plot(x, Y.mean(0), color=COLOR[name], ls=LS[name], lw=1.2, label=name)
        enc = runs[0].get("encoder", "")
        n_states = runs[0]["q"].shape[0]
        first = np.mean([r["curve"]["completion"][:1000].mean() for r in runs])
        c = ci95(eval_metric(runs, "completion", ("seen", "unseen")))
        d = ci95(eval_metric(runs, "detected", ("seen", "unseen")))
        st_rows.append([name, str(n_states), f"{100 * first:.1f}", fmt(*c, pct=True), fmt(*d, pct=True)])
    ax.set_xlabel("Training session")
    ax.set_ylabel("Completion % (MA-150)")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    save(fig, "state_space")
    latex_table("state_space.tex", ["Variant", "$|S|$", "C$_{1..1000}$", "Compl.\\ (\\%)", "Detect.\\ (\\%)"],
                st_rows, "State-representation study: online completion over the first 1000 sessions and "
                "frozen-policy results.", "tab:state")

    # ---------------- lambda sweep ----------------
    lam_rows, lam_pts = [], []
    for lam in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        runs = core["SAGE"][:5] if lam == 1.0 else data[(f"lambda{lam}", "SAGE")]
        if not runs:
            continue
        c = ci95(eval_metric(runs, "completion", ("seen", "unseen")))
        d = ci95(eval_metric(runs, "detected", ("seen", "unseen")))
        t = ci95(eval_metric(runs, "max_tactic", ("seen", "unseen")))
        da = ci95(eval_metric(runs, "detected", ("seen", "unseen"), ("apt",)))
        lam_rows.append([f"{lam:g}", fmt(*t), fmt(*c, pct=True), fmt(*d, pct=True), fmt(*da, pct=True)])
        lam_pts.append((lam, c[0], d[0], da[0]))
    latex_table("lambda.tex", ["$\\lambda$", "$T_L$", "Compl.\\ (\\%)", "Detect.\\ (\\%)", "Detect.\\ APT (\\%)"],
                lam_rows, "Effect of the stealth weight $\\lambda$ in SAIR (5 seeds).", "tab:lambda")
    summary["lambda"] = lam_pts

    # ---------------- scripted-only training, context-free mapper, original hp ----------------
    extra = {}
    rows = []
    for exp, label in (("scriptedonly", "trained on scripted only"), ("ctxfree", "context-free mapper")):
        for name in ("QL-Small [Lin]", "SAGE"):
            runs = data[(exp, name)]
            if not runs:
                continue
            fb = np.mean([r["curve"]["first_block"][-1000:].mean() for r in runs])
            d = eval_metric(runs, "detected", ("seen", "unseen"), ("apt",)).mean()
            dall = eval_metric(runs, "detected", ("seen", "unseen")).mean()
            c = eval_metric(runs, "completion", ("seen", "unseen")).mean()
            extra[f"{exp}|{name}"] = dict(first_block=fb, det_apt=d, det_all=dall, completion=c)
            rows.append([name.replace("[Lin]", "\\cite{lin2026}"), label, f"{100 * fb:.1f}", f"{100 * c:.1f}",
                         f"{100 * dall:.1f}", f"{100 * d:.1f}"])
    for name in ("QL-Small [Lin]", "SAGE"):
        runs = core[name]
        fb = np.mean([r["curve"]["first_block"][-1000:].mean() for r in runs])
        extra[f"core|{name}"] = dict(first_block=fb,
                                     det_apt=eval_metric(runs, "detected", ("seen", "unseen"), ("apt",)).mean(),
                                     det_all=eval_metric(runs, "detected", ("seen", "unseen")).mean(),
                                     completion=eval_metric(runs, "completion", ("seen", "unseen")).mean())
        rows.append([name.replace("[Lin]", "\\cite{lin2026}"), "default (mixed, contextual)",
                     f"{100 * fb:.1f}", f"{100 * extra[f'core|{name}']['completion']:.1f}",
                     f"{100 * extra[f'core|{name}']['det_all']:.1f}", f"{100 * extra[f'core|{name}']['det_apt']:.1f}"])
    runs = data[("orighp", "QL-Small [Lin]")]
    if runs:
        extra["orighp"] = dict(
            completion=eval_metric(runs, "completion", ("seen", "unseen")).mean(),
            det_all=eval_metric(runs, "detected", ("seen", "unseen")).mean(),
            det_apt=eval_metric(runs, "detected", ("seen", "unseen"), ("apt",)).mean(),
            tl=eval_metric(runs, "max_tactic", ("seen", "unseen")).mean(),
            first_block=np.mean([r["curve"]["first_block"][-1000:].mean() for r in runs]))
        rows.append(["QL-Small \\cite{lin2026}", "original hyper-parameters", f"{100 * extra['orighp']['first_block']:.1f}",
                     f"{100 * extra['orighp']['completion']:.1f}", f"{100 * extra['orighp']['det_all']:.1f}",
                     f"{100 * extra['orighp']['det_apt']:.1f}"])
    latex_table("protocol.tex", ["Agent", "Training protocol", "Block@IA", "Compl.", "Det.", "Det.\\ APT"], rows,
                "Effect of the evaluation protocol (all values in \\%). Block@IA: share of the last 1000 training "
                "sessions in which the first request was blocked.", "tab:protocol")
    summary["protocol"] = extra

    # ---------------- Q-table heatmap of SAGE ----------------
    # state = (tactic, FC class, retry, tempo); for each tactic and retry flag show the most-visited cell
    q_all = np.mean([r["q"] for r in core["SAGE"]], axis=0).reshape(12, -1, 2, 2, M.N_ACTIONS)
    v_all = np.sum([r["visits"] for r in core["SAGE"]], axis=0).reshape(q_all.shape).sum(-1)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"])
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.7), sharey=True)
    summary["sage_greedy_by_state"], shown = {}, {}
    for ax, rt, label in ((axes[0], 0, "first attempt"), (axes[1], 1, "retry")):
        q, seen = np.zeros((12, M.N_ACTIONS)), np.zeros(12)
        for t in range(12):
            f, p = np.unravel_index(v_all[t, :, rt].argmax(), v_all[t, :, rt].shape)
            q[t], seen[t] = q_all[t, f, rt, p], v_all[t, f, rt, p]
        qn = (q - q.min(1, keepdims=True)) / (np.ptp(q, 1, keepdims=True) + 1e-9)
        qn[seen == 0] = np.nan                                   # never visited in training
        ax.imshow(qn, cmap=cmap, aspect="auto")
        ax.set_title(label, fontsize=7)
        ax.set_xticks(range(M.N_ACTIONS), M.ACTIONS, rotation=60, fontsize=6)
        ax.set_yticks(range(12), [f"{i + 1} {t}" for i, t in enumerate(M.TACTICS)], fontsize=5.5)
        ax.grid(False)
        greedy = {}
        for t in np.flatnonzero(seen):
            a = int(q[t].argmax())
            greedy[M.TACTICS[t]] = M.ACTIONS[a]
            ax.plot(a, t, marker="o", ms=3, mfc="white", mec="#0d366b", mew=0.7)
        summary["sage_greedy_by_state"][label], shown[label] = greedy, q
    fig.tight_layout(pad=0.4)
    save(fig, "qtable")
    summary["sage_q_mean"] = shown["first attempt"].tolist()
    summary["sage_greedy"] = summary["sage_greedy_by_state"]["first attempt"]
    summary["lin_greedy_seed0"] = {M.TACTICS[t]: M.ACTIONS[int(core["QL-Small [Lin]"][0]["q"][t].argmax())] for t in range(12)}

    # ---------------- fingerprint-cue attribution (re-run frozen policies) ----------------
    cue_tot = {}
    for name in ("QL-Small [Lin]", "Always-Modify+guard", "SAGE"):
        agg = defaultdict(float)
        nd = 0
        for r in core[name][:5]:
            eng, pol = make(name, r["seed"])
            if "q" in r and hasattr(pol, "agent"):
                pol.agent.q = r["q"].copy()
                if r.get("encoder") and r["encoder"] != pol.enc.name:
                    continue
                pol.freeze(True)
            rng = random.Random(4242 + r["seed"])
            for i in range(200):
                camp = (TRAIN_CAMPAIGNS + UNSEEN_CAMPAIGNS)[i % 5]
                m = run_episode(eng, camp, ("opportunistic", "apt")[i % 2], rng, t0=1e9 + i * 1000)
                if m.detected:
                    nd += 1
                    for k, v in m.cues.items():
                        agg[k] += v
        tot = sum(agg.values()) or 1
        cue_tot[name] = dict(n_detected=nd, share={k: v / tot for k, v in sorted(agg.items(), key=lambda kv: -kv[1])})
    summary["cues"] = cue_tot
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    cues = sorted({k for v in cue_tot.values() for k in v["share"]},
                  key=lambda k: -sum(v["share"].get(k, 0) for v in cue_tot.values()))[:7]
    names = list(cue_tot)
    y = np.arange(len(cues))
    for i, name in enumerate(names):
        vals = [100 * cue_tot[name]["share"].get(k, 0) for k in cues]
        col = COLOR.get(name, NEUTRAL)
        ax.barh(y + (i - 1) * 0.27, vals, 0.25, color=col, edgecolor="white", lw=0.5,
                label=f"{name.replace(' [Lin]', ' [5]')} (n={cue_tot[name]['n_detected']})")
    ax.set_yticks(y, [c.replace("_", " ") for c in cues])
    ax.invert_yaxis()
    ax.set_xlabel("Share of suspicion at detection (%)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "cues")

    # ---------------- mapper accuracy ----------------
    acc = {name: float(np.mean([r["curve"]["mapper_acc"].mean() for r in core[name]])) for name in core}
    summary["mapper_acc"] = acc
    summary["main"] = {name: {f"{s}/{key}": ci95(eval_metric(core[name], key, (s,)))
                              for s in ("seen", "unseen")
                              for key in ("max_tactic", "n_requests", "duration", "n_techniques", "completion",
                                          "reached_impact", "detected")} for name in core}
    summary["online_last500"] = {name: {k: float(np.mean([r["curve"][k][-500:].mean() for r in core[name]]))
                                        for k in ("max_tactic", "n_requests", "duration", "completion", "detected")}
                                 for name in core}
    with open(os.path.join(RES, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("n_seeds", "sage_greedy", "lin_greedy_seed0", "lambda", "protocol")},
                     indent=1, default=float))
    print("mapper acc", {k: round(v, 3) for k, v in acc.items()})
    for name in MAIN + ["Always-Modify+guard", "Feign-on-retry*", "SAGE w/o guard", "SAGE w/o SAIR", "SAGE w/o traces"] + STATE_STUDY:
        s = summary["main"][name]
        print(f"{name:22s} " + " ".join(f"{k.split('/')[0][:2]}/{k.split('/')[1][:6]}={v[0]:.3f}" for k, v in s.items()
                                         if k.split('/')[1] in ("max_tactic", "completion", "detected", "n_techniques", "duration")))


if __name__ == "__main__":
    main()
