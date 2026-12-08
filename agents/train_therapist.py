"""Train the session-level therapist agent with PPO (on-policy; a 30-step episode per patient, 64 patients in
parallel in the batched simulator).

python agents/train_therapist.py --seed 0
Writes results/therapist/seed<k>/: final.zip, config.yaml, progress.csv (mean episode return per update).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from envs.therapist_env import TherapistVecEnv  # noqa: E402


class ReturnLogger(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path, self.rows, self.buf = path, [], []

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.buf.append(info["episode"]["r"])
        return True

    def _on_rollout_end(self):
        if self.buf:
            self.rows.append(dict(step=self.num_timesteps, mean_return=float(np.mean(self.buf))))
            self.buf = []

    def _on_training_end(self):
        pd.DataFrame(self.rows).to_csv(self.path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=1_200_000)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--w-c", type=float, default=10.0, help="weight of the recovery (capacity gain) term")
    ap.add_argument("--w-f", type=float, default=2.0, help="weight of the failed-repetition penalty")
    ap.add_argument("--log-std-init", type=float, default=-1.0, help="initial log std of the Gaussian policy")
    ap.add_argument("--out", default="results/therapist")
    args = ap.parse_args()
    torch.set_num_threads(1)
    run_dir = os.path.join(args.out, f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    env = TherapistVecEnv(n=args.n_envs, seed=args.seed, w_c=args.w_c, w_f=args.w_f)
    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, n_steps=30, batch_size=320,
                n_epochs=10, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[64, 64], log_std_init=args.log_std_init))
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(dict(vars(args), algo="PPO", n_steps=30, batch_size=320, n_epochs=10, lr=3e-4,
                            gamma=0.99, gae_lambda=0.95, net_arch=[64, 64], k_range=[0.25, 1.0],
                            c0_range=[0.2, 0.5], u0_range=[0.5, 1.0]), f, sort_keys=False)
    model.learn(total_timesteps=args.timesteps, callback=ReturnLogger(os.path.join(run_dir, "progress.csv")))
    model.save(os.path.join(run_dir, "final.zip"))
    print(f"saved {run_dir}/final.zip")


if __name__ == "__main__":
    main()
