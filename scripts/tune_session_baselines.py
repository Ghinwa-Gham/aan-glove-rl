"""Tune the hand-designed session-level baselines on the TRAINING distribution, with the same reward the RL
therapist is trained on, so the comparison is fair: the RL agent must beat the best constant multiplier ("tuned
AAN") and the best staircase rule, not just the default AAN.

python scripts/tune_session_baselines.py      -> results/session_baseline_tuning.md
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.session_policies import ConstantM, Staircase  # noqa: E402
from envs.therapist_env import TherapistVecEnv  # noqa: E402

N, EPISODES, SEED = 256, 2, 777       # 512 random training patients, seed unused by any training run


def score(policy):
    env = TherapistVecEnv(n=N, seed=SEED)
    rets, succ = [], []
    for _ in range(EPISODES):
        obs = env.reset()
        policy.reset(N)
        ret = np.zeros(N)
        s = []
        for _ in range(30):
            m = policy.act(obs)
            obs, r, done, info = env.step(2 * m[:, None] / 1.5 - 1)
            ret += r
            s.append([i["success"] for i in info])
        rets.append(ret)
        succ.append(np.mean(s))
    return float(np.mean(rets)), float(np.mean(succ))


def main():
    lines = ["| baseline | return (training reward) | success |", "|---|---|---|"]
    best = {}
    cands = [("constant", ConstantM(m)) for m in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)]
    cands += [("staircase", Staircase(down=d, up=u)) for d in (0.05, 0.1, 0.2) for u in (0.2, 0.4, 0.8)]
    for kind, pol in cands:
        r, s = score(pol)
        lines.append(f"| {pol.name} | {r:.3f} | {s:.3f} |")
        print(lines[-1])
        if kind not in best or r > best[kind][1]:
            best[kind] = (pol.name, r)
    lines.append(f"\nBest constant: {best['constant'][0]}; best staircase: {best['staircase'][0]}")
    print(lines[-1])
    with open("results/session_baseline_tuning.md", "w") as f:
        f.write("# Session-level baselines tuned on the training distribution\n\n"
                f"{N * EPISODES} random training patients, same reward as the RL therapist.\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__" and "--hindsight" not in sys.argv:
    main()


def hindsight():
    """Upper bound for ANY constant multiplier: for each patient, the best constant m chosen with hindsight
    (i.e. knowing the patient). Same 512 patients and reward as above. Appends to the tuning file."""
    ms = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5])
    best = []
    for _ in range(1):
        R = []
        for m in ms:
            env = TherapistVecEnv(n=N, seed=SEED)
            ep = []
            for _ in range(EPISODES):
                env.reset()
                ret = np.zeros(N)
                for _ in range(30):
                    _, r, _, _ = env.step(np.full((N, 1), 2 * m / 1.5 - 1))
                    ret += r
                ep.append(ret)
            R.append(np.concatenate(ep))
        best = np.array(R).max(axis=0)
    line = (f"\nPer-patient best constant m chosen with hindsight (knows each patient; not achievable online): "
            f"return {best.mean():.3f}")
    print(line)
    with open("results/session_baseline_tuning.md", "a") as f:
        f.write(line + "\n")


if __name__ == "__main__" and "--hindsight" in sys.argv:
    hindsight()
