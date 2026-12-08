"""Session-level "therapist" MDP: one step = one therapy session, one episode = a 30-session therapy course.

The low level is unchanged: the glove runs the classic forgetting-factor AAN controller inside every session.
The therapist chooses, before each session, an assistance multiplier m in [0, 1.5] applied to the AAN gain
(a = clip(m * g_AAN, 0, 1); m = 1 is exactly the original AAN). It decides from what a therapist can observe after
each session (success, errors, assistance actually given), never from the hidden effort u or capacity c.

Reward per session (training only):  r = w_c * (c_end - c_start)  -  w_f * (1 - success_rate)
  - recovery term: the session's modeled capacity gain (privileged, as in SAC-B: available in simulation, used in
    the reward only, never in the observation); summed over the course it is the total recovery c_30 - c_0;
  - failure term: penalizes unsuccessful repetitions, so recovery cannot be bought with failed therapy.
Because consequences (effort decay, recovery) build up over sessions, this is the long-horizon credit-assignment
problem that the per-session SAC agents could not see.

Observation (13, float32), all from the previous session (zeros before the first one, flagged by index 0):
  0 session index / 30            1 first-session flag          2 success rate          3 mean |e| / 6 deg
  4 mean assistance a             5 mean signed error / 0.1     6 multiplier m used      7-11 per-repetition mean |e| / 0.1
  12 success rate two sessions ago
"""
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from envs.batch_sim import BatchTherapy, type_params
from envs.config import load_config

M_MAX = 1.5
OBS_DIM = 13


def action_to_m(action):
    return M_MAX * (np.clip(np.asarray(action, float).reshape(-1), -1, 1) + 1.0) / 2.0


def make_obs(session, prev, prev2_succ, m_prev, n):
    o = np.zeros((n, OBS_DIM), np.float32)
    o[:, 0] = session / 30.0
    if prev is None:
        o[:, 1] = 1.0
        return o
    o[:, 2] = prev["success_rate"]
    o[:, 3] = prev["mean_abs_e_deg"] / 6.0
    o[:, 4] = prev["mean_a"]
    o[:, 5] = np.clip(prev["mean_signed_e"] / 0.1, -3, 3)
    o[:, 6] = m_prev / M_MAX
    o[:, 7:12] = np.clip(prev["rep_abs_e"].T / 0.1, 0, 5)
    o[:, 12] = prev2_succ
    return o


class TherapistVecEnv(VecEnv):
    """n patients in lock-step (all episodes have exactly 30 steps, so they reset together)."""

    def __init__(self, n=64, seed=0, cfg=None, w_c=10.0, w_f=2.0, sessions=30, k_range=(0.25, 1.0),
                 c0_range=(0.2, 0.5), u0_range=(0.5, 1.0), types=None):
        self.cfg = cfg or load_config()
        self.sim = BatchTherapy(n, self.cfg)
        self.rng = np.random.default_rng(seed)
        self.w_c, self.w_f, self.sessions = w_c, w_f, sessions
        self.k_range, self.c0_range, self.u0_range = k_range, c0_range, u0_range
        self.types = types or self.cfg["env"]["train_types"]
        obs_space = spaces.Box(-5, 5, (OBS_DIM,), np.float32)
        act_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
        super().__init__(n, obs_space, act_space)
        self._actions = None

    def _new_patients(self):
        n, cfg = self.num_envs, self.cfg
        t_idx = self.rng.integers(len(self.types), size=n)
        params = {}
        for i, t in enumerate(self.types):
            p = type_params(cfg, t, n)
            for k, v in p.items():
                params.setdefault(k, np.zeros(n))
                params[k] = np.where(t_idx == i, v, params[k])
        params["k_true"] = self.rng.uniform(*self.k_range, size=n)
        c_max = params["c_max"]
        c0 = np.minimum(self.rng.uniform(*self.c0_range, size=n), c_max)
        u0 = self.rng.uniform(*self.u0_range, size=n)
        self.sim.set_patients(params, c0, u0)
        self.types_now = np.array(self.types)[t_idx]

    def reset(self):
        self._new_patients()
        self.session, self.prev, self.prev2_succ = 0, None, np.zeros(self.num_envs)
        self.m_prev = np.ones(self.num_envs)
        self.ep_ret = np.zeros(self.num_envs)
        return make_obs(0, None, None, None, self.num_envs)

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        m = action_to_m(self._actions)
        st = self.sim.run_session(m, self.rng)
        r = self.w_c * (st["c_end"] - st["c_start"]) - self.w_f * (1.0 - st["success_rate"])
        self.ep_ret += r
        prev_succ = self.prev["success_rate"] if self.prev is not None else np.zeros(self.num_envs)
        self.prev2_succ, self.prev, self.m_prev = prev_succ, st, m
        self.session += 1
        obs = make_obs(self.session, st, self.prev2_succ, m, self.num_envs)
        done = self.session >= self.sessions
        dones = np.full(self.num_envs, done)
        infos = [dict(success=float(st["success_rate"][i]), c=float(st["c_end"][i]), m=float(m[i]))
                 for i in range(self.num_envs)]
        if done:
            for i in range(self.num_envs):
                infos[i]["terminal_observation"] = obs[i]
                infos[i]["episode"] = dict(r=float(self.ep_ret[i]), l=self.sessions, t=0.0)
            obs = self.reset()
        return obs, r.astype(np.float32), dones, infos

    # --- VecEnv boilerplate (no sub-environments) ---
    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs
