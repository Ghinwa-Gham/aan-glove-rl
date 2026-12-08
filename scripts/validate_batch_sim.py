"""Check that envs/batch_sim.py reproduces the original environment (scripts/evaluate.py logic).

For each patient type and policy (AAN, fixed 0.5), runs 30-session therapy runs in both simulators and compares
the session-averaged success, assistance, effort and session-30 capacity. Writes results/batch_sim_validation.md.
python scripts/validate_batch_sim.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.batch_sim import BatchTherapy, type_params  # noqa: E402
from envs.config import load_config  # noqa: E402
from scripts.evaluate import evaluate  # noqa: E402

TYPES = ["fast", "slow", "plateau", "fatigue", "spastic", "reflex"]


def batch_run(cfg, ptype, policy, n=100, sessions=30, seed=0):
    sim = BatchTherapy(n, cfg)
    sim.set_patients(type_params(cfg, ptype, n), cfg["env"]["therapy_c0"], cfg["env"]["therapy_u0"])
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, sessions + 1):
        st = sim.run_session(1.0, rng, fixed_gain=None if policy == "aan" else float(policy.split("_")[1]))
        rows.append(dict(session=s, success_rate=st["success_rate"].mean(), mean_a=st["mean_a"].mean(),
                         mean_u=st["mean_u"].mean(), c_end=st["c_end"].mean(), e=st["mean_abs_e_deg"].mean()))
    return pd.DataFrame(rows)


def summ(df):
    last = df[df.session == df.session.max()]
    return dict(succ=df.success_rate.mean(), a=df.mean_a.mean(), u=df.mean_u.mean(), c30=last.c_end.mean())


def main():
    cfg = load_config()
    out = ["| type | policy | sim | success | assistance | effort | c30 |", "|---|---|---|---|---|---|---|"]
    worst = 0.0
    for t in TYPES:
        for pol in ["aan", "fixed_0.5"]:
            t0 = time.time()
            o = summ(evaluate(pol, t, 30, list(range(100, 105)), cfg=cfg))
            t1 = time.time()
            b = summ(batch_run(cfg, t, pol))
            t2 = time.time()
            for name, r, dt in (("original (5 runs)", o, t1 - t0), ("batched (100 runs)", b, t2 - t1)):
                out.append(f"| {t} | {pol} | {name}, {dt:.0f}s | {r['succ']:.3f} | {r['a']:.3f} | {r['u']:.3f} "
                           f"| {r['c30']:.3f} |")
            worst = max(worst, *(abs(o[k] - b[k]) for k in o))
            print(out[-2]); print(out[-1])
    out.append(f"\nLargest absolute difference over all rows: {worst:.3f}")
    print(out[-1])
    with open("results/batch_sim_validation.md", "w") as f:
        f.write("# Batched simulator vs original environment (30-session therapy runs)\n\n" + "\n".join(out) + "\n")


if __name__ == "__main__":
    main()
