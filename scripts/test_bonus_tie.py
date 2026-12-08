"""Test of the "near-tie" explanation for the success-bonus experiment (Part 2).

Hypothesis: with success bonus 10 and stiffness randomization at lambda = 0.2, a "robust" strategy (help more on
every patient, succeed on stiff fingers) and a "frugal" strategy (help little, fail stiff fingers) earn almost the
same TRAINING reward, so random training differences decide which one each seed learns.

Test: score each of the 5 seeds on its own training reward (bonus 10, lambda 0.2, stiffness U[0.25, 1.0]) on the
same N random training patients (paired), and report per seed: mean return, mean gain on soft fingers (k < 0.5),
success on stiff fingers (k > 0.75), and held-out reflex success (from the evaluation CSVs).

python scripts/test_bonus_tie.py --episodes 300
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import SAC  # noqa: E402

from envs.config import load_config  # noqa: E402
from envs.finger_env import FingerEnv  # noqa: E402

EXP = "p2_sacA_l0.2_k0.25-1_rs10"


def run(model, cfg, episodes):
    env = FingerEnv(cfg, mode="train", lam=0.2, k_range=(0.25, 1.0))
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=50_000 + ep)              # same patients for every policy (paired)
        k, done, ret, gains = env.finger.k_true, False, 0.0, []
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, done, _, info = env.step(act)
            ret += r
            gains.append(info["a"])
        rows.append(dict(ep=ep, k=k, ret=ret, gain=np.mean(gains), succ=np.mean(info["rep_successes"])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    args = ap.parse_args()
    cfg = load_config()
    cfg["reward"]["r_succ"] = 10.0                          # the training reward of these agents
    out, per = [], {}
    for s in range(5):
        model = SAC.load(f"checkpoints/{EXP}/seed{s}/final.zip", device="cpu")
        d = run(model, cfg, args.episodes)
        per[s] = d.ret.values
        refl = pd.concat(pd.read_csv(f) for f in glob.glob(f"results/eval/p2/{EXP}_seed{s}_reflex.csv"))
        out.append(dict(seed=s, train_return=d.ret.mean(), se=d.ret.std(ddof=1) / np.sqrt(len(d)),
                        gain_soft=d[d.k < 0.5].gain.mean(), succ_soft=d[d.k < 0.5].succ.mean(),
                        gain_stiff=d[d.k > 0.75].gain.mean(), succ_stiff=d[d.k > 0.75].succ.mean(),
                        reflex_heldout=refl.success_rate.mean()))
    t = pd.DataFrame(out).set_index("seed").round(3)
    best = t.train_return.idxmax()
    diffs = {s: per[best] - per[s] for s in per if s != best}
    lines = ["# Near-tie test, success bonus 10 + stiffness randomization, lambda = 0.2", "",
             f"Training reward on the same {args.episodes} random training patients (paired), deterministic policies.", "",
             "```", t.to_string(), "```", "",
             f"Paired difference in training return, best seed ({best}) minus each other seed (mean ± standard error):"]
    for s, d in diffs.items():
        lines.append(f"- seed {s}: {d.mean():.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f}")
    corr = np.corrcoef(t.train_return, t.reflex_heldout)[0, 1]
    lines += ["", f"Correlation across seeds between training return and held-out reflex success: {corr:.2f}"]
    os.makedirs("results", exist_ok=True)
    with open("results/bonus_tie_test.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
