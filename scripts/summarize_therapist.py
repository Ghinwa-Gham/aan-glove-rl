"""Tables and figures for the session-level therapist agent (PPO).

python scripts/summarize_therapist.py
Needs: results/therapist/seed*/final.zip and progress.csv; runs the batched evaluation itself
(100 patients per type, c0 = 0.3, u0 = 1.0, evaluation seed 12345) for the baselines and every seed.
Writes results/eval/therapist_all.csv, results/summary_therapist.md and report/figures/therapist_*.{png,pdf}.
"""
import glob
import os
import re
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.eval_therapist import TYPES, build, run  # noqa: E402

TRAIN = ["fast", "slow", "plateau", "fatigue"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BASELINES = {"aan": "AAN (original)", "m=0.8": "Tuned AAN (best constant m = 0.8)",
             "staircase:down=0.05:up=0.8": "Staircase rule (tuned)"}
# per-session agents, from results/summary_p2.md and results/summary_lagrangian.md (same therapy protocol)
REFERENCE = {
    "SAC-A λ=0.2 (per-session, original pick)": dict(train_succ=0.999, train_a=0.185, u30=0.780, c30=0.709,
                                                     spastic=0.031, reflex=0.000),
    "SAC-A λ=0.05 + stiffness rand. (robust rule)": dict(train_succ=1.0, train_a=0.307, u30=0.602, c30=0.653,
                                                         spastic=0.830, reflex=0.991),
    "Constrained SAC (learned λ)": dict(train_succ=1.0, train_a=0.42, u30=0.46, c30=0.59, spastic=0.91, reflex=1.0),
}


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"report/figures/{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate_all():
    rows = []
    specs = list(BASELINES) + sorted(glob.glob("results/therapist/seed*/final.zip"))
    for spec in specs:
        pol = build(spec)
        for t in TYPES:
            for r in run(pol, t):
                r["policy"] = spec
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv("results/eval/therapist_all.csv", index=False)
    return df


def per_policy(df):
    out = []
    for pol, g in df.groupby("policy"):
        last = g[g.session == 30]
        tr, tl = g[g.type.isin(TRAIN)], last[last.type.isin(TRAIN)]
        r = dict(policy=pol, train_succ=tr.success_rate.mean(), train_a=tr.mean_a.mean(), u30=tl.u_end.mean(),
                 c30=tl.c_end.mean())
        for t in ("spastic", "reflex"):
            r[t] = g[g.type == t].success_rate.mean()
            r[f"{t}_c30"] = float(last[last.type == t].c_end.iloc[0])
            r[f"{t}_a"] = g[g.type == t].mean_a.mean()
        out.append(r)
    return pd.DataFrame(out)


def table(pp):
    cols = ["train_succ", "train_a", "u30", "c30", "spastic", "spastic_c30", "reflex", "reflex_c30"]
    head = ("| controller | success (training types) | assistance | effort u at s30 | **recovery c at s30** "
            "| success, spastic | c30, spastic | success, reflex | c30, reflex |")
    lines = [head, "|" + "---|" * 9]
    for name, r in REFERENCE.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.2f}" if c in r else "–" for c in cols) + " |")
    for spec, name in BASELINES.items():
        r = pp[pp.policy == spec].iloc[0]
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")
    th = pp[pp.policy.str.contains("therapist")]
    cells = [f"{th[c].mean():.2f} ± {th[c].std():.2f}" for c in cols]
    lines.append(f"| **RL therapist (PPO, n={len(th)} seeds)** | " + " | ".join(cells) + " |")
    return "\n".join(lines), th


def fig_schedule(df):
    th = df[df.policy.str.contains("therapist")]
    g = th.groupby(["type", "session"]).m.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for t, col in zip(TYPES, SERIES):
        held = t in ("spastic", "reflex")
        ax.plot(g.index, g[t], color=col, lw=2, ls="--" if held else "-",
                label=t + (" (held-out)" if held else ""))
    ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax.text(29.5, 0.95, "original AAN (m = 1)", fontsize=7, color=INK2, ha="right")
    ax.set_xlabel("therapy session", fontsize=9, color=INK)
    ax.set_ylabel("assistance multiplier m\n(chosen by the RL therapist)", fontsize=9, color=INK)
    ax.set_xlim(1, 30)
    ax.set_ylim(0, 1.25)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=3, bbox_to_anchor=(1.0, 0.98))
    fig.suptitle("The learned plan: probe, then fade assistance as the patient recovers", fontsize=10,
                 color=INK, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "therapist_schedule")


def fig_effort(df):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    show = [("aan", "AAN (original)", SERIES[0]), ("m=0.8", "Tuned AAN", SERIES[2]),
            ("therapist", "RL therapist", SERIES[1])]
    for ax, t in zip(axes, ["fast", "spastic"]):
        for key, name, col in show:
            g = df[(df.type == t) & (df.policy.str.contains(key) if key == "therapist" else df.policy == key)]
            mu = g.groupby("session").mean_u.mean()
            ax.plot(mu.index, mu.values, color=col, lw=2, label=name)
        ax.set_title(f"{t} patient" + (" (held-out)" if t == "spastic" else ""), fontsize=9, color=INK)
        ax.set_xlabel("therapy session", fontsize=9, color=INK)
        ax.set_ylim(0, 1.05)
        style(ax)
    axes[0].set_ylabel("patient effort u", fontsize=9, color=INK)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Effort over the therapy course (slacking = effort falling)", fontsize=10, color=INK,
                 x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "therapist_effort")


def fig_recovery(df):
    last = df[df.session == 30].copy()
    last["group"] = np.where(last.policy.str.contains("therapist"), "therapist", last.policy)
    order = [("aan", "AAN (original)"), ("m=0.8", "Tuned AAN"), ("staircase:down=0.05:up=0.8", "Staircase"),
             ("therapist", "RL therapist")]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    x = np.arange(len(TYPES))
    w = 0.18
    for i, ((key, name), col) in enumerate(zip(order, [SERIES[0], SERIES[2], SERIES[3], SERIES[1]])):
        g = last[last.group == key].groupby("type").c_end
        mu, sd = g.mean().reindex(TYPES), g.std().reindex(TYPES).fillna(0)
        ax.bar(x + (i - 1.5) * w, mu.values, width=w - 0.02, color=col, label=name, yerr=sd.values,
               error_kw=dict(lw=0.8, ecolor=INK2))
    ax.set_xticks(x, [t + ("\n(held-out)" if t in ("spastic", "reflex") else "") for t in TYPES], fontsize=8)
    ax.set_ylabel("capacity after 30 sessions", fontsize=9, color=INK)
    ax.set_ylim(0, 1.0)
    style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper right")
    fig.suptitle("Recovery after 30 sessions (start: 0.30)", fontsize=10, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "therapist_recovery")


def fig_learning():
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, f in enumerate(sorted(glob.glob("results/therapist/seed*/progress.csv"))):
        d = pd.read_csv(f)
        ax.plot(d.step / 1e3, d.mean_return.rolling(10, min_periods=1).mean(), color=SERIES[1], lw=1.2,
                alpha=0.8, label="RL therapist (one line per seed)" if i == 0 else None)
    tun = open("results/session_baseline_tuning.md").read()
    for name, pat, col in (("AAN", r"constant_m1 \| ([-\d.]+)", SERIES[0]),
                           ("tuned AAN", r"constant_m0.8 \| ([-\d.]+)", SERIES[2])):
        m = re.search(pat, tun)
        if m:
            ax.axhline(float(m.group(1)), color=col, lw=1, ls="--")
            dy = 0.08 if name == "tuned AAN" else -0.22
            ax.text(1190, float(m.group(1)) + dy, name, fontsize=7, color=INK2, ha="right")
    ax.set_ylim(0, 4.5)
    ax.set_xlabel("training steps (thousands of sessions)", fontsize=9, color=INK)
    ax.set_ylabel("return per therapy course\n(stochastic policy, smoothed)", fontsize=9, color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Learning curves (baselines: deterministic, same reward)", fontsize=10, color=INK,
                 x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "therapist_learning")


def main():
    df = evaluate_all()
    pp = per_policy(df)
    tab, th = table(pp)
    tun = open("results/session_baseline_tuning.md").read().split("\n", 2)[2]
    md = ["# Session-level RL therapist (PPO) vs AAN", "",
          "Batched simulator (validated against the original environment, `results/batch_sim_validation.md`),",
          "100 patients per type, c0 = 0.3, u0 = 1.0, 30 sessions, evaluation seed 12345. Per-session agents copied",
          "from earlier summaries (same protocol, original environment).", "", tab, "",
          "## Per seed", "", pp.round(3).to_markdown(index=False), "",
          "## Baseline tuning (training distribution, same reward)", "", tun]
    with open("results/summary_therapist.md", "w") as f:
        f.write("\n".join(md))
    fig_schedule(df)
    fig_effort(df)
    fig_recovery(df)
    fig_learning()
    print(tab)


if __name__ == "__main__":
    main()
