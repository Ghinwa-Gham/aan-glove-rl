"""Baseline policies. Common interface: act(obs, info) -> gain a in [0, 1]; reset_session() at each session start.

Observation layout (DESIGN 2.7): obs[4] is the normalized tracking error e_n.
`info` carries the hidden u and c_eff; only the oracle reads them (privileged, reference line only).
"""
import numpy as np


class Policy:
    name = "policy"

    def reset_session(self):
        pass

    def act(self, obs, info):
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, info):
        return float(self.rng.uniform(0.0, 1.0))


class FixedPolicy(Policy):
    def __init__(self, a):
        self.a = float(a)
        self.name = "zero" if a == 0 else f"fixed_{a}"

    def act(self, obs, info):
        return self.a


class AANPolicy(Policy):
    """Forgetting-factor assist-as-needed gain (Wolbrecht 2008, as used in Kim 2026).

    g <- clip(f*g + kappa*|e_n|, 0, 1) every control step; carried across repetitions, reset to g0 each session.
    kappa is the AAN gain (called gamma_aan in DESIGN.md; gamma is the RL discount factor).
    """
    name = "aan"

    def __init__(self, f=0.99, kappa=0.1, g0=0.5):
        self.f, self.kappa, self.g0 = f, kappa, g0
        self.g = g0

    def reset_session(self):
        self.g = self.g0

    def act(self, obs, info):
        self.g = float(np.clip(self.f * self.g + self.kappa * abs(float(obs[4])), 0.0, 1.0))
        return self.g


class OraclePolicy(Policy):
    """a = clip(1 - u * c_eff, 0, 1). Uses hidden state from `info`; reference only, never a fair competitor."""
    name = "oracle"

    def act(self, obs, info):
        return float(np.clip(1.0 - info["u"] * info["c_eff"], 0.0, 1.0))


class SB3Policy(Policy):
    """Deterministic policy from a Stable-Baselines3 SAC checkpoint (.zip)."""

    def __init__(self, path, name=None):
        from stable_baselines3 import SAC
        self.model = SAC.load(path, device="cpu")
        self.name = name or str(path)

    def act(self, obs, info):
        action, _ = self.model.predict(obs, deterministic=True)
        return float(np.clip((float(np.asarray(action).reshape(-1)[0]) + 1.0) / 2.0, 0.0, 1.0))


def make_policy(spec, seed=0):
    """Build a policy from a name (random, zero, fixed_0.5, fixed_1.0, aan, oracle) or a checkpoint path."""
    if spec == "random":
        return RandomPolicy(seed)
    if spec == "zero":
        return FixedPolicy(0.0)
    if spec.startswith("fixed_"):
        return FixedPolicy(float(spec.split("_", 1)[1]))
    if spec == "aan":
        return AANPolicy()
    if spec == "oracle":
        return OraclePolicy()
    return SB3Policy(spec)
