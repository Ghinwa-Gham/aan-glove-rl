"""Explainability for the session-level RL therapist.

1. Feature attribution: SHAP values (permutation explainer) of the chosen assistance multiplier m with respect to
   the 13 observation features, on states visited by each policy on random training patients; mean |SHAP| per
   feature, for all 5 seeds.
2. Response curves: m as one feature is varied while the others stay at their observed values (partial dependence).
3. Policy distillation: a depth-3 decision tree fitted to imitate the PPO policy (seed 0), refined with two DAgger
   iterations (states visited by the tree, labelled by PPO). The tree's rules are printed, its fidelity (R^2 on
   held-out states) measured, and the tree is deployed as a therapist on all 6 patient types and on the training
   reward, to test whether the readable rules alone reproduce the behaviour.

python scripts/explain_therapist.py
Writes results/explainability.md, results/therapist_tree_rules.txt, results/eval/therapist_tree.csv and
report/figures/therapist_{shap,pdp}.{png,pdf}.
"""
import glob
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shap  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.tree import DecisionTreeRegressor, export_text  # noqa: E402

from agents.session_policies import ConstantM, PPOTherapist  # noqa: E402
from envs.therapist_env import M_MAX, TherapistVecEnv  # noqa: E402
from scripts.eval_therapist import TYPES, run  # noqa: E402
from scripts.tune_session_baselines import score  # noqa: E402

FEATURES = ["session index", "first-session flag", "success rate", "mean |error|", "mean assistance",
            "mean signed error", "previous m", "rep 1 |error|", "rep 2 |error|", "rep 3 |error|", "rep 4 |error|",
            "rep 5 |error|", "success 2 sessions ago"]
GROUPS = {"success rate": [2], "success 2 sessions ago": [12], "mean signed error (lag)": [5],
          "previous m": [6], "per-repetition |error| (5)": [7, 8, 9, 10, 11], "mean |error|": [3],
          "mean assistance": [4], "session index": [0], "first-session flag": [1]}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEEDS = sorted(glob.glob("results/therapist/seed*/final.zip"))


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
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


class _Wrap:
    """Lets any session policy (or a fitted tree) act inside TherapistVecEnv and records the observations."""

    def __init__(self, act):
        self.act_fn = act
        self.name = "wrapped"
        self.obs = []

    def reset(self, n):
        pass

    def act(self, obs):
        self.obs.append(obs.copy())
        return self.act_fn(obs)


def collect(act, n=256, episodes=2, seed=999):
    """States visited by a policy on random training patients (seed unused by training and tuning)."""
    env = TherapistVecEnv(n=n, seed=seed)
    w = _Wrap(act)
    for _ in range(episodes):
        obs = env.reset()
        for _ in range(30):
            m = w.act(obs)
            obs, _, _, _ = env.step(2 * m[:, None] / M_MAX - 1)
    return np.concatenate(w.obs)


def ppo_fn(path):
    pol = PPOTherapist(path)
    return lambda X: pol.act(np.asarray(X, np.float32))


def shap_values(f, X, rng, n_explain=400, n_background=100):
    bg = X[rng.choice(len(X), n_background, replace=False)]
    ex = X[rng.choice(len(X), n_explain, replace=False)]
    explainer = shap.explainers.Permutation(f, shap.maskers.Independent(bg), max_evals=2 * X.shape[1] + 1)
    return explainer(ex).values, ex


def main():
    rng = np.random.default_rng(0)
    lines = ["# Explainability of the RL therapist", ""]

    # ---- 1. SHAP for every seed -------------------------------------------------
    imp = []
    for path in SEEDS:
        f = ppo_fn(path)
        X = collect(f)
        sv, _ = shap_values(f, X, rng)
        a = np.abs(sv).mean(axis=0)
        imp.append({g: float(a[idx].sum()) for g, idx in GROUPS.items()})
        if path == SEEDS[0]:
            sv0, X0 = sv, X
    imp = pd.DataFrame(imp)
    order = imp.mean().sort_values(ascending=True).index
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(order))
    ax.barh(y, imp[order].mean(), xerr=imp[order].std(), color=BLUE, height=0.6,
            error_kw=dict(lw=0.8, ecolor=INK2))
    ax.set_yticks(y, order, fontsize=8)
    ax.set_xlabel("mean |SHAP value| on the chosen multiplier m", fontsize=9, color=INK)
    style(ax)
    fig.suptitle("What the RL therapist looks at (5 seeds; bar = mean, line = std)", fontsize=10, color=INK,
                 x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "therapist_shap")
    tot = imp.mean().sum()
    lines += ["## 1. Feature attribution (SHAP, permutation explainer)", "",
              "Mean |SHAP| of the multiplier m, states from 512 random training patients per seed, 400 explained "
              "states, 100 background states. Grouped features are summed.", "",
              "| feature | mean over 5 seeds | std | share |", "|---|---|---|---|"]
    for g in order[::-1]:
        lines.append(f"| {g} | {imp[g].mean():.3f} | {imp[g].std():.3f} | {100 * imp[g].mean() / tot:.0f}% |")

    # ---- 2. response curves (partial dependence, seed 0) --------------------------
    f0 = ppo_fn(SEEDS[0])
    base = X0[rng.choice(len(X0), 300, replace=False)]
    base = base[base[:, 1] < 0.5]                                   # after the first session
    curves = {"mean assistance": (4, np.linspace(0, 1, 11)), "success rate": (2, np.linspace(0, 1, 11)), "mean signed error (lag)": (5, np.linspace(-1, 2, 13)),
              "previous m": (6, np.linspace(0, 1, 11)), "session index": (0, np.linspace(1 / 30, 29 / 30, 15))}
    fig, axes = plt.subplots(1, 5, figsize=(10.0, 2.5), sharey=True)
    pdp_rows = []
    for ax, (name, (j, grid)) in zip(axes, curves.items()):
        vals = []
        for v in grid:
            Xg = base.copy()
            Xg[:, j] = v
            if j == 2:                                               # keep the redundant success feature consistent
                Xg[:, 12] = np.where(Xg[:, 12] > 0, Xg[:, 12], 0)
            vals.append(f0(Xg).mean())
        xs = grid * (M_MAX if j == 6 else 1) * (30 if j == 0 else 1) * (0.1 if j == 5 else 1)
        ax.plot(xs, vals, color=ORANGE, lw=2)
        ax.set_xlabel({"mean assistance": "assistance the AAN actually\ngave last session",
                       "success rate": "last session's success rate",
                       "mean signed error (lag)": "last mean signed error\n(x 60 deg; + = finger lags)",
                       "previous m": "previous multiplier m",
                       "session index": "session number"}[name], fontsize=8, color=INK)
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        pdp_rows.append(f"| {name} | {min(vals):.2f} | {max(vals):.2f} | {vals[0]:.2f} → {vals[-1]:.2f} |")
    axes[0].set_ylabel("chosen multiplier m\n(average)", fontsize=9, color=INK)
    fig.suptitle("How the decision responds to each input (others kept as observed; seed 0)", fontsize=10,
                 color=INK, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "therapist_pdp")
    lines += ["", "## 2. Response curves (partial dependence, seed 0)", "",
              "| varied input | min m | max m | m at low end → high end of the range |", "|---|---|---|---|"] + pdp_rows

    # ---- 3. distil into a decision tree (DAgger) --------------------------------
    X = collect(f0, seed=999)
    Y = f0(X)
    Xte = collect(f0, seed=4242)
    Yte = f0(Xte)
    for it in range(3):
        tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=0).fit(X, Y)
        tree_fn = lambda Z, t=tree: np.clip(t.predict(np.asarray(Z)), 0, M_MAX)  # noqa: E731
        if it < 2:                                                   # DAgger: states the tree visits, PPO labels
            Xn = collect(tree_fn, seed=1000 + it)
            X, Y = np.concatenate([X, Xn]), np.concatenate([Y, f0(Xn)])
    r2_ppo_states = r2_score(Yte, tree_fn(Xte))
    Xtree = collect(tree_fn, seed=4343)
    r2_tree_states = r2_score(f0(Xtree), tree_fn(Xtree))
    rules = export_text(tree, feature_names=FEATURES, decimals=3)
    with open("results/therapist_tree_rules.txt", "w") as fh:
        fh.write("Depth-3 decision tree distilled from the PPO therapist (seed 0), 2 DAgger iterations.\n"
                 "Leaf value = assistance multiplier m. Feature scaling: see envs/therapist_env.py\n"
                 "(success in [0,1]; mean |error| / 6 deg; signed error / 0.1; previous m / 1.5; per-rep |e| / 0.1;"
                 " session index / 30).\n\n" + rules)

    class TreePolicy(ConstantM):
        def __init__(self):
            self.name = "tree"

        def act(self, obs):
            return tree_fn(obs)

    rows = []
    for name, pol in (("tree", TreePolicy()), ("ppo_seed0", PPOTherapist(SEEDS[0], "ppo_seed0")),
                      ("aan", ConstantM(1.0, "aan"))):
        for t in TYPES:
            for r in run(pol, t):
                r["policy"] = name
                rows.append(r)
    ev = pd.DataFrame(rows)
    ev.to_csv("results/eval/therapist_tree.csv", index=False)
    ret_tree, succ_tree = score(TreePolicy())
    ret_ppo, succ_ppo = score(PPOTherapist(SEEDS[0]))
    tab = ["| policy | training reward | success, training types | assistance | recovery c30, training types "
           "| success, spastic | success, reflex |", "|---|---|---|---|---|---|---|"]
    for name, rr in (("PPO therapist (seed 0)", (ret_ppo, "ppo_seed0")), ("Decision tree (depth 3)",
                                                                           (ret_tree, "tree")),
                     ("AAN", (None, "aan"))):
        g = ev[ev.policy == rr[1]]
        tr = g[g.type.isin(TYPES[:4])]
        last = tr[tr.session == 30]
        ret = f"{rr[0]:.2f}" if rr[0] is not None else "3.14"
        tab.append(f"| {name} | {ret} | {tr.success_rate.mean():.3f} | {tr.mean_a.mean():.3f} | "
                   f"{last.c_end.mean():.3f} | {g[g.type == 'spastic'].success_rate.mean():.3f} | "
                   f"{g[g.type == 'reflex'].success_rate.mean():.3f} |")
    lines += ["", "## 3. Distilled decision tree (seed 0)", "",
              f"Fidelity (R² of the tree's m vs PPO's m): {r2_ppo_states:.3f} on states PPO visits, "
              f"{r2_tree_states:.3f} on states the tree itself visits. {tree.get_n_leaves()} leaves.", "",
              "Deployed as the therapist (batched simulator, 100 patients per type; training reward on the same "
              "512 patients as the baseline tuning):", ""] + tab + ["", "Rules:", "", "```", rules, "```"]
    with open("results/explainability.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
