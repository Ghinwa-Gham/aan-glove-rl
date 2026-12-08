"""Train one SAC agent (DESIGN step 7).

python agents/train_sac.py --reward A --lam 0.0 --seed 0
python agents/train_sac.py --reward B --lam 0.05 --beta 20 --seed 0

Writes results/<exp>/seed<k>/: final.zip, config.yaml (with seed and git hash), monitor.csv,
evaluations.npz (EvalCallback), checkpoints/, tb/ (TensorBoard).
"""
import argparse
import os
import subprocess
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

from envs.config import load_config  # noqa: E402
from envs.finger_env import FingerEnv  # noqa: E402

# Fixed evaluation patients during training (DESIGN step 7): c in {0.3, 0.6} x {fast, slow}, train mode.
EVAL_PATIENTS = [("fast", 0.3), ("fast", 0.6), ("slow", 0.3), ("slow", 0.6)]


class FixedPatientCycle(gym.Wrapper):
    """Each reset uses the next fixed evaluation patient (u0 = 1.0), so EvalCallback always sees the same four."""

    def __init__(self, env):
        super().__init__(env)
        self.i = 0

    def reset(self, seed=None, options=None):
        ptype, c = EVAL_PATIENTS[self.i % len(EVAL_PATIENTS)]
        self.i += 1
        return self.env.reset(seed=seed, options={"patient_type": ptype, "c": c, "u": 1.0})


def exp_name(reward, lam, beta, k_range=None):
    name = f"sacA_l{lam:g}" if reward == "A" else f"sacB_l{lam:g}_b{beta:g}"
    if k_range:                                  # Part 2 experiments get a "p2_" prefix
        name = f"p2_{name}_k{k_range[0]:g}-{k_range[1]:g}"
    return name


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", choices=["A", "B"], default="A")
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--learning-starts", type=int, default=None)
    ap.add_argument("--eval-freq", type=int, default=10_000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--k-range", type=float, nargs=2, default=None,
                    help="Part 2: sample finger stiffness uniformly in [lo, hi] each training episode")
    ap.add_argument("--r-succ", type=float, default=None,
                    help="Part 2: success bonus used in TRAINING only (evaluation keeps the default)")
    args = ap.parse_args()

    cfg = load_config()
    train_cfg = load_config()
    if args.r_succ is not None:
        train_cfg["reward"]["r_succ"] = args.r_succ
    s = cfg["sac"]
    lam = cfg["reward"]["lam"] if args.lam is None else args.lam
    beta = cfg["reward"]["beta"] if args.beta is None else args.beta
    timesteps = args.timesteps or s["total_timesteps"]
    torch.set_num_threads(2)

    k_range = tuple(args.k_range) if args.k_range else None
    name = exp_name(args.reward, lam, beta, k_range)
    if args.r_succ is not None:
        name = f"{name if name.startswith('p2_') else 'p2_' + name}_rs{args.r_succ:g}"
    run_dir = os.path.join(args.out, name, f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    env = Monitor(FingerEnv(train_cfg, mode="train", reward=args.reward, lam=lam, beta=beta,
                            k_range=k_range),
                  os.path.join(run_dir, "monitor.csv"))
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    # evaluation uses the BASE reward (reward A) at the same lambda, on fixed nominal patients
    eval_env = Monitor(FixedPatientCycle(FingerEnv(cfg, mode="train", reward="A", lam=lam)))
    eval_env.reset(seed=10_000 + args.seed)

    model = SAC(
        "MlpPolicy", env, seed=args.seed, device=s["device"], verbose=0,
        policy_kwargs=dict(net_arch=s["net_arch"]), gamma=s["gamma"], learning_rate=s["learning_rate"],
        buffer_size=s["buffer_size"], batch_size=s["batch_size"], tau=s["tau"], train_freq=s["train_freq"],
        gradient_steps=s["gradient_steps"], ent_coef=s["ent_coef"],
        learning_starts=args.learning_starts if args.learning_starts is not None else s["learning_starts"],
        tensorboard_log=os.path.join(run_dir, "tb"),
    )
    callbacks = [
        EvalCallback(eval_env, n_eval_episodes=len(EVAL_PATIENTS), eval_freq=args.eval_freq,
                     log_path=run_dir, best_model_save_path=None, deterministic=True, verbose=0),
        CheckpointCallback(save_freq=50_000, save_path=os.path.join(run_dir, "checkpoints"), name_prefix="sac"),
    ]
    run_cfg = dict(cfg, run=dict(reward=args.reward, lam=lam, beta=beta, seed=args.seed,
                                 timesteps=timesteps, git_hash=git_hash(),
                                 k_range=list(k_range) if k_range else None,
                                 r_succ_train=train_cfg["reward"]["r_succ"]))
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(run_cfg, f, sort_keys=False)

    model.learn(total_timesteps=timesteps, callback=callbacks, tb_log_name="sac", progress_bar=False)
    model.save(os.path.join(run_dir, "final.zip"))
    print(f"saved {os.path.join(run_dir, 'final.zip')}")


if __name__ == "__main__":
    main()
