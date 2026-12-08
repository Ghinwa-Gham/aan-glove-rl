"""Tables and figures for the constrained-SAC (Lagrangian) and adversarial-curriculum experiments.

python scripts/summarize_lagrangian.py
Reads results/lagr*/seed*/lambda_log.csv and results/eval/lagr/*.csv.
Writes results/summary_lagrangian.md and report/figures/{lambda_dynamics,curriculum,robustness_vs_help}.{png,pdf}.

Reference rows for earlier agents (fixed lambda) are copied from results/summary_p2.md (same evaluation protocol:
therapy runs, 30 sessions, eval seeds 100-104, mean over 5 training seeds); their checkpoints are not in this copy.
"""
import glob
import os
import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN = ["fast", "slow", "plateau", "fatigue"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"lagr_t0.9": "Constrained SAC", "lagr_adv_t0.9": "Constrained SAC + adversarial patient",
         "aan_base": "AAN (rerun here)"}
COLOR = {"lagr_t0.9": BLUE, "lagr_adv_t0.9": ORANGE}

# from results/summary_p2.md (succ, a averaged over sessions; c30, u30 at session 30)
REFERENCE = {
    "SAC-A λ=0.2 (original pick)":            dict(train_succ=0.999, train_a=0.185, u30=0.780, c30=0.709, spastic=0.031, reflex=0.000),
    "SAC-A λ=0.05 (robust rule)":            dict(train_succ=1.000, train_a=0.292, u30=0.593, c30=0.650, spastic=0.761, reflex=0.886),
    "SAC-A λ=0.05 + stiffness rand.":         dict(train_succ=1.000, train_a=0.307, u30=0.602, c30=0.653, spastic=0.830, reflex=0.991),
    "AAN (report)":                           dict(train_succ=1.000, train_a=0.431, u30=0.533, c30=0.624, spastic=1.000, reflex=1.000),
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
    os.makedirs("report/figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"report/figures/{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_eval():
    rows = []
    for f in glob.glob("results/eval/lagr/*.csv"):
        m = re.match(r"(.+?)_(seed\d+|base)_(\w+)\.csv", os.path.basename(f))
        if not m:
            continue
        exp, seed, ptype = m.groups()
        exp = "aan_base" if exp == "aan" else exp
        df = pd.read_csv(f)
        last = df[df.session == df.session.max()]
        rows.append(dict(exp=exp, seed=seed, type=ptype, succ=df.success_rate.mean(), a=df.mean_a.mean(),
                         u=df.mean_u.mean(), e=df.mean_abs_e.mean(), c30=last.c_end.mean(), u30=last.mean_u.mean()))
    return pd.DataFrame(rows)


def per_seed(ev):
    """One row per (exp, seed): training-type averages and held-out successes."""
    out = []
    for (exp, seed), g in ev.groupby(["exp", "seed"]):
        tr = g[g.type.isin(TRAIN)]
        r = dict(exp=exp, seed=seed, train_succ=tr.succ.mean(), train_a=tr.a.mean(), u30=tr.u30.mean(),
                 c30=tr.c30.mean(), train_e=tr.e.mean())
        for t in ("spastic", "reflex"):
            h = g[g.type == t]
            r[t] = float(h.succ.iloc[0]) if len(h) else np.nan
            r[f"{t}_a"] = float(h.a.iloc[0]) if len(h) else np.nan
        out.append(r)
    return pd.DataFrame(out)


def final_lambdas():
    rows = []
    for f in glob.glob("results/lagr*/seed*/lambda_log.csv"):
        exp, seed = f.split(os.sep)[1], f.split(os.sep)[2]
        d = pd.read_csv(f)
        rows.append(dict(exp=exp, seed=seed, lam_final=d.lam.iloc[-1], lam_last100=d.lam.tail(100).mean()))
    return pd.DataFrame(rows)


def table(ps, lam):
    cols = ["train_succ", "train_a", "u30", "c30", "spastic", "reflex"]
    lines = ["| agent | λ (learned) | success, training types | assistance a | effort u at s30 | capacity c at s30 "
             "| success, spastic (held-out) | success, reflex (held-out) |", "|" + "---|" * 8]
    for name, r in REFERENCE.items():
        lines.append(f"| {name} | fixed | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")
    for exp in ["aan_base", "lagr_t0.9", "lagr_adv_t0.9"]:
        g = ps[ps.exp == exp]
        if g.empty:
            continue
        cells = []
        for c in cols:
            cells.append(f"{g[c].mean():.2f}" + (f" ± {g[c].std():.2f}" if len(g) > 1 else ""))
        lg = lam[lam.exp == exp]
        lam_txt = f"{lg.lam_last100.mean():.3f} ± {lg.lam_last100.std():.3f}" if len(lg) else "–"
        lines.append(f"| **{LABEL[exp]}** (n={len(g)}) | {lam_txt} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fig_lambda():
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True)
    for exp, col in COLOR.items():
        for i, f in enumerate(sorted(glob.glob(f"results/{exp}/seed*/lambda_log.csv"))):
            d = pd.read_csv(f)
            x = d.step / 1000
            a1.plot(x, d.lam, color=col, lw=1.5, alpha=0.9, label=LABEL[exp] if i == 0 else None)
            a2.plot(x, d.worst.rolling(5, min_periods=1).mean(), color=col, lw=1.5, alpha=0.9)
    for lam_ref, txt in ((0.2, "original pick λ=0.2"), (0.05, "robust rule λ=0.05")):
        a1.axhline(lam_ref, color=INK2, lw=0.8, ls=":")
        a1.text(1, lam_ref + 0.008, txt, fontsize=7, color=INK2)
    a2.axhline(0.9, color=INK2, lw=0.8, ls="--")
    a2.text(1, 0.915, "constraint: 90% success", fontsize=7, color=INK2)
    a1.set_ylabel("assistance price λ", fontsize=9, color=INK)
    a2.set_ylabel("worst-group success\n(EMA)", fontsize=9, color=INK)
    a2.set_xlabel("training steps (thousands)", fontsize=9, color=INK)
    a2.set_ylim(0, 1.05)
    for ax in (a1, a2):
        style(ax)
    a1.legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("λ is learned by dual ascent instead of swept", fontsize=10, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "lambda_dynamics")


def fig_curriculum():
    files = sorted(glob.glob("results/lagr_adv_t0.9/seed*/lambda_log.csv"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    names = ["soft finger (k 0.25–0.5)", "medium (k 0.5–0.75)", "stiff finger (k 0.75–1.0)"]
    for b, (nm, col) in enumerate(zip(names, [AQUA, YELLOW, MAGENTA])):
        curves = []
        for f in files:
            d = pd.read_csv(f)
            p = d.filter(regex=fr"^p_.*_k{b}$").sum(axis=1)
            curves.append(np.interp(np.linspace(0, d.step.max(), 200), d.step, p))
        x = np.linspace(0, pd.read_csv(files[0]).step.max(), 200) / 1000
        ax.plot(x, np.mean(curves, axis=0), color=col, lw=2, label=nm)
    ax.axhline(1 / 3, color=INK2, lw=0.8, ls=":")
    ax.text(200, 1 / 3 + 0.008, "uniform sampling", ha="right", fontsize=7, color=INK2)
    ax.set_ylabel("probability of\nbeing sampled", fontsize=9, color=INK)
    ax.set_xlabel("training steps (thousands)", fontsize=9, color=INK)
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_ylim(0.2, 0.6)
    fig.suptitle("The adversarial patient presents stiff fingers more often", fontsize=10, color=INK,
                 x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "curriculum")


def fig_tradeoff(ps):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    pts = [(n, r["train_a"], (r["spastic"] + r["reflex"]) / 2, INK2, "o") for n, r in REFERENCE.items()]
    for exp in ["lagr_t0.9", "lagr_adv_t0.9"]:
        g = ps[ps.exp == exp]
        if g.empty:
            continue
        held = (g.spastic + g.reflex) / 2
        ax.scatter(g.train_a, held, s=28, color=COLOR[exp], alpha=0.45, edgecolor="white", lw=1, zorder=3)
        pts.append((LABEL[exp] + " (mean)", g.train_a.mean(), held.mean(), COLOR[exp], "D"))
    offs = {"AAN (report)": (-10, 9, "right"), "SAC-A λ=0.05 + stiffness rand.": (-8, 5, "right"), "Constrained SAC (mean)": (8, -12, "left"),
            "Constrained SAC + adversarial patient (mean)": (6, 8, "left")}
    for n, x, y, col, mk in pts:
        ax.scatter([x], [y], s=64 if mk == "D" else 44, color=col, marker=mk, edgecolor="white", lw=2, zorder=4)
        dx, dy, ha = offs.get(n, (6, -3, "left"))
        ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK, ha=ha)
    ax.text(0.99, 0.03, "faint dots = individual training seeds", transform=ax.transAxes, ha="right",
            fontsize=7, color=INK2)
    ax.set_xlim(0.15, 0.68)
    ax.set_xlabel("mean assistance on training patients (lower = more patient effort)", fontsize=9, color=INK)
    ax.set_ylabel("success on held-out patients\n(mean of spastic and reflex)", fontsize=9, color=INK)
    ax.set_ylim(-0.05, 1.08)
    style(ax)
    fig.suptitle("Robustness vs. assistance (top-left is best)", fontsize=10, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "robustness_vs_help")


def main():
    ev = load_eval()
    ps = per_seed(ev)
    lam = final_lambdas()
    md = ["# Constrained SAC (learned λ) and adversarial patient curriculum",
          "", "Therapy runs: 30 sessions, evaluation seeds 100-104, one row per agent (mean ± std over training seeds).",
          "Fixed-λ rows are copied from `results/summary_p2.md` (5 training seeds each).", "",
          table(ps, lam), "", "## Per seed", "", ps.round(3).to_markdown(index=False), "",
          "## Learned λ (mean over the last 100 training episodes)", "", lam.round(3).to_markdown(index=False), ""]
    os.makedirs("results", exist_ok=True)
    with open("results/summary_lagrangian.md", "w") as f:
        f.write("\n".join(md))
    fig_lambda()
    fig_curriculum()
    fig_tradeoff(ps)
    print("\n".join(md[:8]))


if __name__ == "__main__":
    main()
