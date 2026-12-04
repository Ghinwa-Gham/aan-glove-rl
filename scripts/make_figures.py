"""Figures from logged CSVs / eval files (never drawn by hand).

python scripts/make_figures.py --headline --type fast --csv "results/eval/*_fast.csv" --out report/figures/headline_fast.png
python scripts/make_figures.py --tradeoff --csv "results/eval/*.csv" --out report/figures/tradeoff.png
python scripts/make_figures.py --learning results/sacA_l0 results/sacA_l0.05 --out report/figures/learning_sacA.png

CSV columns (scripts/evaluate.py): policy,type,seed,session,success_rate,mean_a,mean_u,c_start,c_end,mean_abs_e,base_return,...
Shaded bands are +-1 std over evaluation seeds (headline) or training seeds (learning curves).
"""
import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Okabe-Ito colour-blind-safe palette
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
BASELINE_ORDER = ["zero", "fixed_0.5", "fixed_1.0", "random", "aan", "oracle"]
# fixed colours for baselines (greys/earth tones), so SAC lines can use a separate blue-yellow ramp
BASELINE_COLORS = {"zero": "#000000", "fixed_0.5": "#999999", "fixed_1.0": "#D55E00", "random": "#C8C8C8",
                   "aan": "#009E73", "oracle": "#CC79A7"}


def colors_for(labels):
    sac = [x for x in labels if x not in BASELINE_COLORS]
    ramp = plt.cm.viridis(np.linspace(0.0, 0.85, max(len(sac), 1)))
    out = dict(BASELINE_COLORS)
    out.update({lab: ramp[i] for i, lab in enumerate(sac)})
    return out
PANELS = [("mean_a", "assist gain a"), ("mean_u", "patient effort u"),
          ("c_end", "patient capacity c"), ("success_rate", "success rate")]


def short_name(policy):
    """Turn a checkpoint path into a label like 'SAC-A l=0.05' or 'SAC-B l=0.05 b=20'."""
    m = re.search(r"sacB_l([\d.]+)_b([\d.]+)", str(policy))
    if m:
        return f"SAC-B λ={m.group(1)} β={m.group(2)}"
    m = re.search(r"sacA_l([\d.]+)", str(policy))
    if m:
        return f"SAC-A λ={m.group(1)}"
    return str(policy)


def load(patterns):
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"no CSV files match {patterns}")
    d = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    d["label"] = d["policy"].map(short_name)
    return d


def ordered_labels(d):
    labels = list(dict.fromkeys(d["label"]))
    base = [b for b in BASELINE_ORDER if b in labels]
    return base + sorted(x for x in labels if x not in base)


def save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight")
    print(f"saved {out} (+ .pdf)")


def headline(d, ptype, out):
    d = d[d["type"] == ptype]
    labels = ordered_labels(d)
    cmap = colors_for(labels)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharex=True)
    for lab in labels:
        g = d[d["label"] == lab].groupby("session")
        color = cmap[lab]
        style = "--" if lab == "oracle" else "-"
        for ax, (col, _) in zip(axes, PANELS):
            m, s = g[col].mean(), g[col].std().fillna(0)
            ax.plot(m.index, m.values, style, color=color, lw=1.8, label=lab)
            ax.fill_between(m.index, (m - s).values, (m + s).values, color=color, alpha=0.15, lw=0)
    for ax, (_, ylabel) in zip(axes, PANELS):
        ax.set_xlabel("session")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    fig.suptitle(f"Therapy runs, patient type '{ptype}' (mean ± 1 std over evaluation seeds)", fontsize=10)
    fig.tight_layout()
    save(fig, out)


Y_LABELS = {"mean_u": "mean patient effort u", "success_rate": "success rate", "c_end": "patient capacity c"}


def tradeoff(d, out, y="mean_u"):
    g = d.groupby("label")[["mean_a", y]].mean()
    cmap = colors_for(list(g.index))
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    sac_a = g[g.index.str.startswith("SAC-A")].sort_values("mean_a")
    sac_b = g[g.index.str.startswith("SAC-B")].sort_values("mean_a")
    base = g[~g.index.str.startswith("SAC")]
    for lab, row in base.iterrows():
        ax.scatter(row.mean_a, row[y], marker="s", s=55, color=cmap[lab], label=lab, edgecolor="k", lw=0.4)
    if len(sac_a):
        ax.plot(sac_a.mean_a, sac_a[y], "-o", color="#0072B2", ms=6, lw=1, label="SAC-A (one point per λ)")
        for i, (lab, row) in enumerate(sac_a.iterrows()):
            ax.annotate(lab.replace("SAC-A ", ""), (row.mean_a, row[y]), fontsize=7,
                        xytext=(6, -10 if i % 2 else 6), textcoords="offset points")
    for (lab, row), mk in zip(sac_b.iterrows(), ["^", "v", "D", "P", "X"]):
        ax.plot(row.mean_a, row[y], mk, color="#E69F00", ms=7, mec="k", mew=0.4, ls="none",
                label=lab.replace("λ", "λ").replace("SAC-B ", "SAC-B "))
    ax.set_xlabel("mean assist gain a (sessions 1–30, all types)")
    ax.set_ylabel(Y_LABELS.get(y, y))
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, out)


def learning(exp_dirs, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, exp in enumerate(exp_dirs):
        curves, steps = [], None
        for f in sorted(glob.glob(os.path.join(exp, "seed*", "evaluations.npz"))):
            z = np.load(f)
            steps = z["timesteps"] if steps is None else steps
            n = min(len(steps), len(z["timesteps"]))
            steps = steps[:n]
            curves = [c[:n] for c in curves] + [z["results"].mean(axis=1)[:n]]
        if not curves:
            print(f"no evaluations.npz under {exp}")
            continue
        c = np.vstack(curves)
        m, s = c.mean(axis=0), c.std(axis=0)
        color = PALETTE[i % len(PALETTE)]
        ax.plot(steps, m, color=color, label=f"{short_name(exp)} ({len(curves)} seeds)")
        ax.fill_between(steps, m - s, m + s, color=color, alpha=0.2, lw=0)
    ax.set_xlabel("training steps")
    ax.set_ylabel("evaluation return (base reward)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--headline", action="store_true")
    mode.add_argument("--tradeoff", action="store_true")
    mode.add_argument("--learning", nargs="+", metavar="EXP_DIR")
    ap.add_argument("--csv", nargs="+", default=["results/eval/*.csv"])
    ap.add_argument("--type", default="fast")
    ap.add_argument("--y", default="mean_u", help="trade-off y metric: mean_u, success_rate or c_end")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.headline:
        headline(load(args.csv), args.type, args.out)
    elif args.tradeoff:
        tradeoff(load(args.csv), args.out, args.y)
    else:
        learning(args.learning, args.out)


if __name__ == "__main__":
    main()
