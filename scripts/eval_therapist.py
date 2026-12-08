"""Evaluate session-level policies on 30-session therapy runs in the batched simulator.

Each (policy, patient type): n patients starting at c0 = 0.3, u0 = 1.0 (the report's protocol), nominal stiffness
of the type, evaluation seed fixed (different from every training seed).
Writes one CSV row per (policy, type, session) with means over patients.

python scripts/eval_therapist.py --policies aan tuned staircase results/therapist/seed0/final.zip --out results/eval/therapist.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.session_policies import ConstantM, PPOTherapist, Staircase  # noqa: E402
from envs.batch_sim import BatchTherapy, type_params  # noqa: E402
from envs.config import load_config  # noqa: E402
from envs.therapist_env import make_obs  # noqa: E402

TYPES = ["fast", "slow", "plateau", "fatigue", "spastic", "reflex"]


def build(spec):
    if spec == "aan":
        return ConstantM(1.0, "aan")
    if spec.startswith("m="):
        return ConstantM(float(spec[2:]))
    if spec.startswith("staircase"):
        parts = dict(p.split("=") for p in spec.split(":")[1:]) if ":" in spec else {}
        return Staircase(down=float(parts.get("down", 0.1)), up=float(parts.get("up", 0.3)))
    return PPOTherapist(spec, name=spec)


def run(policy, ptype, n=100, sessions=30, seed=12345, cfg=None, k_true=None, c0=0.3, u0=1.0):
    cfg = cfg or load_config()
    sim = BatchTherapy(n, cfg)
    sim.set_patients(type_params(cfg, ptype, n, k_true), c0, u0)
    rng = np.random.default_rng(seed)
    policy.reset(n)
    prev, prev2, m_prev, rows = None, np.zeros(n), np.ones(n), []
    for s in range(sessions):
        obs = make_obs(s, prev, prev2, m_prev, n)
        m = policy.act(obs)
        st = sim.run_session(m, rng)
        prev2 = prev["success_rate"] if prev is not None else np.zeros(n)
        prev, m_prev = st, m
        rows.append(dict(policy=policy.name, type=ptype, session=s + 1, m=m.mean(), m_std=m.std(),
                         success_rate=st["success_rate"].mean(), mean_a=st["mean_a"].mean(),
                         mean_u=st["mean_u"].mean(), c_end=st["c_end"].mean(), u_end=st["u_end"].mean(),
                         mean_abs_e=st["mean_abs_e_deg"].mean()))
    return rows


def summarize(df):
    g = df.groupby(["policy", "type"])
    s = g.agg(success=("success_rate", "mean"), a=("mean_a", "mean"), m=("m", "mean"))
    last = df[df.session == df.session.max()].set_index(["policy", "type"])
    s["c30"], s["u30"] = last.c_end, last.u_end
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for spec in args.policies:
        pol = build(spec)
        for t in args.types:
            rows += run(pol, t, n=args.n)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(summarize(df).round(3).to_string())


if __name__ == "__main__":
    main()
