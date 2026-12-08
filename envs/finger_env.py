"""Gymnasium environment: one therapy session = K repetitions of a flex/extend movement.

Observation (9, float32): theta, theta_dot, theta_ref, theta_ref_dot, tracking error, phase in repetition,
repetition index, previous repetition mean |error|, previous action. u and c are HIDDEN (only in `info`).
Action: Box(-1, 1), rescaled to the assist gain a in [0, 1].
Reward per control step: -w_e * e_n^2 - lam * a^2, plus r_succ at the end of a successful repetition.
SAC-B ("B") adds beta * (u_after - u_before) per repetition and beta_c * (c_next - c) at episode end.
terminated=True after K repetitions (time is in the observation, so this is a finite-horizon MDP).
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec

from envs.config import load_config
from envs.finger import Finger
from envs.patient import Patient, sample_training_patient

_LOW = np.array([-0.1, -3, -0.1, -3, -2, 0, 0, 0, 0], dtype=np.float32)
_HIGH = np.array([1.1, 3, 1.1, 3, 2, 1, 1, 2, 1], dtype=np.float32)

class FingerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, mode="train", reward="A", sigma_override=None, lam=None, beta=None,
                 k_range=None):
        """k_range: (lo, hi) finger stiffness sampled per training episode (Part 2; None = patient type's value).
"""
        assert mode in ("train", "therapy") and reward in ("A", "B")
        self.k_range = k_range
        self.cfg = cfg or load_config()
        self.mode, self.reward_kind = mode, reward
        self.sigma_override = sigma_override
        e, r = self.cfg["env"], self.cfg["reward"]
        self.K = e["K"]
        self.pos_scale, self.vel_scale = e["pos_scale"], e["vel_scale"]
        self.w_e = r["w_e"]
        self.lam = r["lam"] if lam is None else lam
        self.beta = r["beta"] if beta is None else beta
        self.r_succ, self.e_tol = r["r_succ"], r["e_tol"]
        self.steps_per_rep = int(round(
            2 * self.cfg["trajectory"]["T_half"] / (self.cfg["physics"]["dt_phys"] * self.cfg["physics"]["substeps"])))
        self.dt_ctrl = self.cfg["physics"]["dt_phys"] * self.cfg["physics"]["substeps"]
        self.max_steps = self.K * self.steps_per_rep
        self.theta_tgt = np.deg2rad(self.cfg["trajectory"]["theta_tgt_deg"])
        self.finger = Finger(self.cfg)
        self.traj = self.finger.traj
        self.patient = None
        self.freeze_effort = False
        # a spec lets gymnasium's check_env run its render-mode check without a warning
        self.spec = EnvSpec(id="FingerAAN-v0", entry_point="envs.finger_env:FingerEnv", max_episode_steps=None)
        self._low, self._high = _LOW, _HIGH
        self.observation_space = spaces.Box(self._low, self._high, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        make_new = (self.patient is None) or self.mode == "train" or options.get("new_patient", False) \
            or "patient_type" in options
        if make_new:
            self.patient = self._make_patient(options)
        self.patient.rng = self.np_random
        self.patient.freeze_effort = self.freeze_effort
        self.patient.u_hist = []
        if self.k_range and self.mode == "train" and make_new:
            self.patient.p["k_true"] = float(self.np_random.uniform(*self.k_range))
        self.finger.reset()
        self.finger.k_true = self.patient.k_true
        self.step_idx = 0
        self.rep_abs, self.rep_signed = [], []
        self.prev_rep_abs_e = 0.0
        self.prev_a = 0.0
        self.ep_base_return = 0.0
        self.rep_success_list = []
        return self._obs(), self._info(0.0, 0.0, 0.0, 0.0, 0.0, False)

    def _make_patient(self, options):
        e = self.cfg["env"]
        ov = self.sigma_override
        if "patient_type" in options:
            ptype = options["patient_type"]
            c = options.get("c", e["therapy_c0"])
            u = options.get("u", e["therapy_u0"])
            p = Patient(ptype, self.np_random, c, u, self.cfg, sigma_override=ov)
            if "k_true" in options:            # Part 2 validation: same type with a different finger stiffness
                p.p["k_true"] = float(options["k_true"])
            return p
        if self.mode == "train":
            p = sample_training_patient(self.np_random, self.cfg, sigma_override=ov)
            p.c = options.get("c", p.c)
            p.u = options.get("u", p.u)
            return p
        return Patient("fast", self.np_random, e["therapy_c0"], e["therapy_u0"], self.cfg, sigma_override=ov)

    # ------------------------------------------------------------------ helpers
    def _time(self):
        return self.step_idx * self.dt_ctrl

    def _error(self, t):
        return (float(self.traj.ref(t)[0]) - self.finger.theta) / self.theta_tgt

    def _obs(self):
        t = self._time()
        th_ref, thd_ref, _, _ = (float(x) for x in self.traj.ref(t))
        rep = min(self.step_idx // self.steps_per_rep, self.K - 1)
        phase = (t % self.traj.T_rep) / self.traj.T_rep
        obs = np.array([
            self.finger.theta / self.pos_scale,
            self.finger.theta_dot / self.vel_scale,
            th_ref / self.pos_scale,
            thd_ref / self.vel_scale,
            self._error(t),
            phase,
            rep / (self.K - 1),
            self.prev_rep_abs_e,
            self.prev_a,
        ], dtype=np.float32)
        return np.clip(obs, self._low, self._high)

    def _info(self, a, tau_p, tau_a, e_n, r_base, rep_success):
        t = self._time()
        return {
            "u": self.patient.u, "c": self.patient.c, "c_eff": self.patient.c_eff(t), "a": a, "e_n": e_n,
            "rep": min(self.step_idx // self.steps_per_rep, self.K - 1), "rep_success": rep_success,
            "patient_type": self.patient.ptype, "tau_patient": tau_p, "tau_assist": tau_a, "r_base": r_base,
        }

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = float(np.clip((float(np.asarray(action).reshape(-1)[0]) + 1.0) / 2.0, 0.0, 1.0))
        t = self._time()
        self.patient.new_noise()
        tau_p, tau_a = self.finger.step_ctrl(a, self.patient, t)
        self.step_idx += 1
        e_n = self._error(self._time())
        self.rep_abs.append(abs(e_n))
        self.rep_signed.append(e_n)

        r_base = -self.w_e * e_n**2 - self.lam * a**2
        r_shaped = 0.0
        rep_success = False

        if self.step_idx % self.steps_per_rep == 0:                    # end of a repetition
            mean_abs = float(np.mean(self.rep_abs))
            rep_success = mean_abs <= self.e_tol
            if rep_success:
                r_base += self.r_succ
            u_before = self.patient.u
            self.patient.end_repetition(float(np.mean(self.rep_signed)))
            if self.reward_kind == "B":
                r_shaped += self.beta * (self.patient.u - u_before)
            self.prev_rep_abs_e = mean_abs
            self.rep_abs, self.rep_signed = [], []
            self.rep_success_list.append(rep_success)

        terminated = self.step_idx >= self.max_steps
        info = self._info(a, tau_p, tau_a, e_n, r_base, rep_success)
        if terminated:
            if self.mode == "therapy":
                c_old, c_new = self.patient.end_session()
            else:
                c_old, c_new = self.patient.c, self.patient.predict_recovery()
            if self.reward_kind == "B":
                r_shaped += (self.beta / self.patient.p["alpha"]) * (c_new - c_old)
            info.update(c_old=c_old, c_next=c_new, rep_successes=list(self.rep_success_list))
        self.prev_a = a
        self.ep_base_return += r_base
        reward = r_base + r_shaped
        return self._obs(), float(reward), terminated, False, info


def _smoke():
    env = FingerEnv(mode="train")
    obs, info = env.reset(seed=0)
    rng = np.random.default_rng(0)
    done, ret = False, 0.0
    while not done:
        obs, r, done, _, info = env.step(env.action_space.sample())
        ret += r
    print(f"random episode (train, {info['patient_type']}): return {ret:.1f}, c_next {info['c_next']:.3f}")

    env = FingerEnv(mode="therapy")
    obs, info = env.reset(seed=0, options={"patient_type": "fast", "c": 0.3, "u": 1.0})
    print(f"{'rep':>3} {'mean|e| deg':>12} {'success':>8} {'u':>6}")
    done, ret, errs = False, 0.0, []
    while not done:
        a = np.clip(1.0 - info["u"] * info["c_eff"], 0.0, 1.0)
        obs, r, done, _, info = env.step(np.array([2 * a - 1]))
        ret += info["r_base"]
        errs.append(abs(info["e_n"]) * 60)
        if env.step_idx % env.steps_per_rep == 0:
            k = env.step_idx // env.steps_per_rep
            print(f"{k:3d} {np.mean(errs):12.2f} {str(info['rep_success']):>8} {info['u']:6.2f}")
            errs = []
    print(f"oracle episode return {ret:.2f}, c_next {info['c_next']:.3f}")


if __name__ == "__main__":
    import sys
    if "--smoke" in sys.argv:
        _smoke()
