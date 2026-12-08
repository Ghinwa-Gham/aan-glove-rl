"""Session-level policies: they choose the AAN assistance multiplier m before each session.

All share  act(obs) -> m (array, one per patient)  and  reset(n).
  ConstantM(1.0)  = the original AAN controller
  ConstantM(m*)   = "tuned AAN": the best constant multiplier on the TRAINING types
  Staircase       = a hand-written therapist rule: less help after a fully successful session, more after a failure
  PPOTherapist    = the learned session-level agent
"""
import numpy as np

from envs.therapist_env import M_MAX, action_to_m


class ConstantM:
    def __init__(self, m, name=None):
        self.m = float(m)
        self.name = name or f"constant_m{m:g}"

    def reset(self, n):
        pass

    def act(self, obs):
        return np.full(len(obs), self.m)


class Staircase:
    """m starts at m0; after a session: success == 1 -> m - down, otherwise m + up (clipped to [0, M_MAX])."""

    def __init__(self, m0=1.0, down=0.1, up=0.3, name=None):
        self.m0, self.down, self.up = m0, down, up
        self.name = name or f"staircase_d{down:g}_u{up:g}"

    def reset(self, n):
        self.m = np.full(n, self.m0)

    def act(self, obs):
        first = obs[:, 1] > 0.5
        succ = obs[:, 2]
        new = np.where(succ >= 1.0 - 1e-9, self.m - self.down, self.m + self.up)
        self.m = np.where(first, self.m0, np.clip(new, 0.0, M_MAX))
        return self.m.copy()


class PPOTherapist:
    def __init__(self, path, name=None):
        from stable_baselines3 import PPO
        self.model = PPO.load(path, device="cpu")
        self.name = name or str(path)

    def reset(self, n):
        pass

    def act(self, obs):
        a, _ = self.model.predict(obs, deterministic=True)
        return action_to_m(a)
