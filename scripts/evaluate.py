"""Therapy-run evaluation: one patient, N sessions, effort u and capacity c carry over between sessions.

python scripts/evaluate.py --policy oracle --type fast --sessions 30 --seeds 100-104 --out results/eval/oracle_fast.csv

--policy is a baseline name (random, zero, fixed_0.5, fixed_1.0, aan, oracle) or a path to an SB3 SAC .zip.
Evaluation always reports the BASE reward (reward A at the evaluation lambda), also for SAC-B checkpoints.
One CSV row per (policy, type, seed, session).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.baselines import make_policy  # noqa: E402
from envs.config import load_config  # noqa: E402
from envs.finger_env import FingerEnv  # noqa: E402

COLUMNS = ["policy", "type", "seed", "session", "success_rate", "mean_a", "mean_u", "c_start", "c_end",
           "mean_abs_e", "base_return", "a_std_rep", "frac_a_low"]


def parse_seeds(text):
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def run_therapy(policy, ptype, seed, sessions, cfg, lam, k_true=None):
    env = FingerEnv(cfg, mode="therapy", reward="A", lam=lam)
    options = {"patient_type": ptype, "c": cfg["env"]["therapy_c0"], "u": cfg["env"]["therapy_u0"]}
    if k_true is not None:
        options["k_true"] = k_true
    obs, info = env.reset(seed=seed, options=options)
    rows = []
    for session in range(1, sessions + 1):
        if session > 1:
            obs, info = env.reset()          # therapy mode keeps the same patient (u, c carry over)
        policy.reset_session()
        c_start = info["c"]
        done, ret = False, 0.0
        gains, us, errs = [], [], []
        while not done:
            a = policy.act(obs, info)
            obs, _, done, _, info = env.step(np.array([2 * a - 1], dtype=np.float32))
            ret += info["r_base"]
            gains.append(a)
            us.append(info["u"])
            errs.append(abs(info["e_n"]) * np.rad2deg(env.theta_tgt))
        g = np.array(gains).reshape(env.K, -1)
        rows.append(dict(
            policy=policy.name, type=ptype, seed=seed, session=session,
            success_rate=float(np.mean(info["rep_successes"])), mean_a=float(np.mean(gains)),
            mean_u=float(np.mean(us)), c_start=c_start, c_end=info["c_next"],
            mean_abs_e=float(np.mean(errs)), base_return=ret,
            a_std_rep=float(g.std(axis=1).mean()), frac_a_low=float(np.mean(np.array(gains) < 0.05))))
    return rows


def evaluate(policy_spec, ptype, sessions, seeds, lam=0.1, cfg=None, k_true=None):
    cfg = cfg or load_config()
    rows = []
    for seed in seeds:
        policy = make_policy(policy_spec, seed=seed)
        rows += run_therapy(policy, ptype, seed, sessions, cfg, lam, k_true)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["k_true"] = k_true if k_true is not None else cfg["patient_types"][ptype]["k_true"]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--type", default="fast")
    ap.add_argument("--sessions", type=int, default=30)
    ap.add_argument("--seeds", default="100-104")
    ap.add_argument("--lam", type=float, default=0.1, help="lambda used for the reported base return")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=float, default=None,
                    help="Part 2 validation: override the patient type's finger stiffness (N m/rad)")
    args = ap.parse_args()
    df = evaluate(args.policy, args.type, args.sessions, parse_seeds(args.seeds), args.lam,
                  k_true=args.k)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    last = df[df.session == df.session.max()]
    print(f"{df.policy.iloc[0]:12s} {args.type:8s} session {df.session.max()}: "
          f"u={last.mean_u.mean():.2f} c={last.c_end.mean():.2f} success={last.success_rate.mean():.2f} "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
