"""Run a session-level policy in the ORIGINAL environment (envs/finger_env.py, scripts/evaluate.py protocol:
30 sessions, evaluation seeds 100-104, c0 = 0.3, u0 = 1.0), to confirm that results from the batched simulator
carry over. The low level is the original AANPolicy with its gain multiplied by the session's m.

python scripts/verify_therapist_original.py --policy results/therapist/seed0/final.zip --out results/eval/therapist_original/seed0.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.baselines import AANPolicy  # noqa: E402
from envs.config import load_config  # noqa: E402
from envs.finger_env import FingerEnv  # noqa: E402
from envs.therapist_env import make_obs  # noqa: E402
from scripts.eval_therapist import build  # noqa: E402

TYPES = ["fast", "slow", "plateau", "fatigue", "spastic", "reflex"]


def run(policy, ptype, seed, sessions=30, cfg=None):
    cfg = cfg or load_config()
    env = FingerEnv(cfg, mode="therapy", reward="A")
    obs, info = env.reset(seed=seed, options={"patient_type": ptype, "c": 0.3, "u": 1.0})
    aan = AANPolicy()
    policy.reset(1)
    prev, prev2, m_prev, rows = None, np.zeros(1), np.ones(1), []
    for s in range(sessions):
        if s > 0:
            obs, info = env.reset()
        m = float(policy.act(make_obs(s, prev, prev2, m_prev, 1))[0])
        aan.reset_session()
        done, gains, errs, us = False, [], [], []
        c_start = info["c"]
        while not done:
            a = float(np.clip(m * aan.act(obs, info), 0.0, 1.0))
            obs, _, done, _, info = env.step(np.array([2 * a - 1], dtype=np.float32))
            gains.append(a); errs.append(info["e_n"]); us.append(info["u"])
        e = np.array(errs).reshape(env.K, -1)
        st = dict(success_rate=np.array([np.mean(info["rep_successes"])]), mean_a=np.array([np.mean(gains)]),
                  mean_abs_e_deg=np.array([np.mean(np.abs(e)) * 60.0]), mean_signed_e=np.array([e.mean()]),
                  rep_abs_e=np.abs(e).mean(axis=1)[:, None])
        prev2 = prev["success_rate"] if prev is not None else np.zeros(1)
        prev, m_prev = st, np.array([m])
        rows.append(dict(policy=policy.name, type=ptype, seed=seed, session=s + 1, m=m,
                         success_rate=st["success_rate"][0], mean_a=st["mean_a"][0], mean_u=float(np.mean(us)),
                         c_start=c_start, c_end=info["c_next"], u_end=info["u"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--seeds", default="100-104")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.seeds.split("-"))
    rows = []
    for t in args.types:
        for sd in range(lo, hi + 1):
            rows += run(build(args.policy), t, sd)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    g = df.groupby("type")
    out = g.agg(success=("success_rate", "mean"), a=("mean_a", "mean"), m=("m", "mean"))
    last = df[df.session == 30].groupby("type")
    out["c30"], out["u30"] = last.c_end.mean(), last.u_end.mean()
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
