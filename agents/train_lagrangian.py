"""Constrained SAC (Lagrangian) with an optional adversarial patient curriculum.

Problem (constrained MDP):
    minimise   mean assistance  a^2
    subject to success rate >= target  on the WORST training patient group

Instead of sweeping lambda and picking one afterwards, lambda is a Lagrange multiplier learned during training by
dual ascent, once per episode:
    lambda <- clip(lambda - eta * (target - worst_group_success), 0, lambda_max)
If the agent fails too often on some patient group, assistance becomes cheaper (lambda falls); if it succeeds
everywhere, assistance becomes more expensive (lambda rises). (Formally, lambda = 1/mu where mu is the multiplier of
the success constraint in  L = assistance - mu * (success - target); mu rises when the constraint is violated.)

Reward relabelling: the environment returns the reward WITHOUT the assistance penalty (lam=0). The replay buffer
subtracts lambda_current * a^2 when it samples a batch, using the stored action (a = (action + 1) / 2). So old
transitions are always scored with the current lambda and the critic never mixes rewards from different lambdas.

Adversarial curriculum (--curriculum): patient groups = 4 training types x 3 stiffness bins. At every reset the
group is drawn with probability 0.5 * uniform + 0.5 * proportional to its failure rate (1 - success EMA), so the
"patient" keeps presenting the cases the agent currently fails on. Held-out types (spastic, reflex) are never used.

python agents/train_lagrangian.py --seed 0                   # constrained SAC, uniform stiffness randomisation
python agents/train_lagrangian.py --seed 0 --curriculum      # + adversarial curriculum
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.buffers import ReplayBuffer  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

from envs.config import load_config  # noqa: E402
from envs.finger_env import FingerEnv  # noqa: E402
from envs.patient import Patient  # noqa: E402


# ---------------------------------------------------------------- shared state between env, buffer and callback
class Curriculum:
    """Success estimates per patient group, the sampling weights, and the current lambda."""

    def __init__(self, types, k_bins, lam0, adversarial, ema=0.1):
        self.groups = [(t, i) for t in types for i in range(len(k_bins))]
        self.k_bins = k_bins
        self.succ = {g: 0.5 for g in self.groups}       # neutral prior
        self.seen = {g: 0 for g in self.groups}
        self.lam = lam0
        self.adversarial = adversarial
        self.ema = ema

    def probs(self):
        n = len(self.groups)
        uni = np.full(n, 1.0 / n)
        if not self.adversarial:
            return uni
        fail = np.array([1.0 - self.succ[g] for g in self.groups]) + 1e-3
        return 0.5 * uni + 0.5 * fail / fail.sum()

    def sample(self, rng):
        i = int(rng.choice(len(self.groups), p=self.probs()))
        t, b = self.groups[i]
        lo, hi = self.k_bins[b]
        return t, b, float(rng.uniform(lo, hi))

    def update(self, group, success_rate):
        self.seen[group] += 1
        self.succ[group] += self.ema * (success_rate - self.succ[group])

    def worst(self):
        return min(self.succ.values())


class CurriculumFingerEnv(FingerEnv):
    """FingerEnv whose training patient (type and stiffness) is drawn by the Curriculum."""

    def __init__(self, cfg, curriculum, **kw):
        super().__init__(cfg, mode="train", reward="A", lam=0.0, **kw)   # penalty is added in the buffer
        self.cur = curriculum
        self.group = None

    def _make_patient(self, options):
        if "patient_type" in options:
            return super()._make_patient(options)
        e = self.cfg["env"]
        t, b, k = self.cur.sample(self.np_random)
        c = self.np_random.uniform(e["train_c_low"], self.cfg["patient_types"][t]["c_max"])
        u = self.np_random.uniform(e["train_u_low"], e["train_u_high"])
        p = Patient(t, self.np_random, c, u, self.cfg)
        p.p["k_true"] = k
        self.group = (t, b)
        return p

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        info["group"] = self.group
        return obs, r, term, trunc, info


class LagrangianReplayBuffer(ReplayBuffer):
    """Relabels rewards at sampling time: r = r_env - lambda_current * a^2, with a = (action + 1) / 2."""

    curriculum = None   # set after construction

    def _get_samples(self, batch_inds, env=None):
        s = super()._get_samples(batch_inds, env)
        a = (s.actions.clamp(-1, 1) + 1.0) / 2.0
        rewards = s.rewards - float(self.curriculum.lam) * a.pow(2).sum(dim=1, keepdim=True)
        return s._replace(rewards=rewards)


class DualAscentCallback(BaseCallback):
    """At each episode end: update the group's success estimate, then take one dual-ascent step on lambda."""

    def __init__(self, curriculum, target, eta, lam_max, log_path, warmup_episodes):
        super().__init__()
        self.cur, self.target, self.eta, self.lam_max = curriculum, target, eta, lam_max
        self.log_path, self.warmup = log_path, warmup_episodes
        self.episodes, self.rows = 0, []

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if not done:
                continue
            self.episodes += 1
            g = info["group"]
            sr = float(np.mean(info["rep_successes"]))
            self.cur.update(g, sr)
            if self.episodes > self.warmup:      # lambda frozen while the critic warms up
                gap = self.target - self.cur.worst()
                self.cur.lam = float(np.clip(self.cur.lam - self.eta * gap, 0.0, self.lam_max))
            self.rows.append(dict(episode=self.episodes, step=self.num_timesteps, lam=self.cur.lam,
                                  group=f"{g[0]}_k{g[1]}", success=sr, worst=self.cur.worst(),
                                  mean_succ=float(np.mean(list(self.cur.succ.values()))),
                                  **{f"p_{t}_k{b}": float(p) for (t, b), p in
                                     zip(self.cur.groups, self.cur.probs())}))
            self.logger.record("lagrangian/lambda", self.cur.lam)
            self.logger.record("lagrangian/worst_group_success", self.cur.worst())
        return True

    def _on_training_end(self):
        import pandas as pd
        pd.DataFrame(self.rows).to_csv(self.log_path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--curriculum", action="store_true", help="adversarial (failure-weighted) patient sampling")
    ap.add_argument("--target", type=float, default=0.9, help="required success rate on the worst group")
    ap.add_argument("--lam0", type=float, default=0.2, help="initial lambda (the original frugal pick)")
    ap.add_argument("--eta", type=float, default=0.02, help="dual step size per episode")
    ap.add_argument("--warmup", type=int, default=50, help="episodes with lambda frozen at lam0 (critic warm-up)")
    ap.add_argument("--lam-max", type=float, default=0.5)
    ap.add_argument("--k-range", type=float, nargs=2, default=[0.25, 1.0])
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = load_config()
    s = cfg["sac"]
    torch.set_num_threads(1)
    lo, hi = args.k_range
    edges = np.linspace(lo, hi, 4)
    k_bins = [(float(edges[i]), float(edges[i + 1])) for i in range(3)]
    cur = Curriculum(cfg["env"]["train_types"], k_bins, args.lam0, args.curriculum)

    name = "lagr" + ("_adv" if args.curriculum else "") + f"_t{args.target:g}"
    run_dir = os.path.join(args.out, name, f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    env = Monitor(CurriculumFingerEnv(cfg, cur), os.path.join(run_dir, "monitor.csv"),
                  info_keywords=())
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)

    LagrangianReplayBuffer.curriculum = cur
    model = SAC(
        "MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
        policy_kwargs=dict(net_arch=s["net_arch"]), gamma=s["gamma"], learning_rate=s["learning_rate"],
        buffer_size=s["buffer_size"], batch_size=s["batch_size"], tau=s["tau"], train_freq=s["train_freq"],
        gradient_steps=s["gradient_steps"], ent_coef=s["ent_coef"], learning_starts=s["learning_starts"],
        replay_buffer_class=LagrangianReplayBuffer,
    )
    timesteps = args.timesteps or s["total_timesteps"]
    cb = DualAscentCallback(cur, args.target, args.eta, args.lam_max, os.path.join(run_dir, "lambda_log.csv"),
                            warmup_episodes=args.warmup)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(dict(cfg, run=dict(vars(args), k_bins=k_bins, timesteps=timesteps)), f, sort_keys=False)
    model.learn(total_timesteps=timesteps, callback=cb, progress_bar=False)
    model.save(os.path.join(run_dir, "final.zip"))
    with open(os.path.join(run_dir, "final_state.json"), "w") as f:
        json.dump(dict(lam=cur.lam, succ={f"{t}_k{b}": v for (t, b), v in cur.succ.items()},
                       seen={f"{t}_k{b}": v for (t, b), v in cur.seen.items()}), f, indent=1)
    print(f"saved {run_dir}/final.zip  final lambda {cur.lam:.3f}  worst-group success {cur.worst():.2f}")


if __name__ == "__main__":
    main()
