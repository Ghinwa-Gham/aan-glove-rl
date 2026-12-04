"""Analytic check S9: with effort frozen, the trained policy's mean gain should be close to 1 - u*c.

python scripts/analytic_check.py --ckpt results/sacA_l0/seed0/final.zip

The patient is the `fast` type with u = 1 and c = u*c, effort frozen (test hook), default noise.
Pass criterion (DESIGN S9): |mean a - (1 - u*c)| <= 0.10 for u*c in {0.2, 0.5, 0.8}.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.baselines import SB3Policy  # noqa: E402
from envs.finger_env import FingerEnv  # noqa: E402


def check(ckpt, products=(0.2, 0.5, 0.8), seeds=(100, 101, 102), tol=0.10):
    policy = SB3Policy(ckpt)
    rows = []
    for uc in products:
        gains = []
        for seed in seeds:
            env = FingerEnv(mode="therapy")
            env.freeze_effort = True
            obs, info = env.reset(seed=seed, options={"patient_type": "fast", "c": uc, "u": 1.0})
            done = False
            while not done:
                a = policy.act(obs, info)
                obs, _, done, _, info = env.step(np.array([2 * a - 1], dtype=np.float32))
                gains.append(a)
        mean_a = float(np.mean(gains))
        rows.append((uc, mean_a, 1.0 - uc, abs(mean_a - (1.0 - uc)) <= tol))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    rows = check(args.ckpt)
    print(f"{'u*c':>5} {'mean a':>8} {'1-u*c':>7} {'pass':>5}")
    for uc, mean_a, target, ok in rows:
        print(f"{uc:5.1f} {mean_a:8.3f} {target:7.2f} {str(ok):>5}")
    print("S9 PASSED" if all(r[3] for r in rows) else "S9 FAILED")


if __name__ == "__main__":
    main()
