"""Part 2 options: stiffness randomization and the reflex patient type.
All are off by default; the default environment must be unchanged."""
import numpy as np
import pytest

from envs.finger_env import FingerEnv
from envs.patient import Patient
from envs.config import load_config


def test_default_env_unchanged():
    env = FingerEnv()
    assert env.observation_space.shape == (9,)
    assert env.k_range is None


def test_stiffness_randomization_in_training_only():
    env = FingerEnv(k_range=(0.25, 1.0))
    ks = []
    for ep in range(40):
        env.reset(seed=ep)
        ks.append(env.finger.k_true)
    assert 0.25 <= min(ks) and max(ks) <= 1.0 and np.std(ks) > 0.1
    th = FingerEnv(mode="therapy", k_range=(0.25, 1.0))
    th.reset(seed=0, options={"patient_type": "fast"})
    assert th.finger.k_true == 0.50


def test_reflex_resists_fast_extension_only():
    p = Patient("reflex", np.random.default_rng(0), 0.5, 1.0, load_config())
    assert p.reflex_torque(+1.0) == 0.0          # flexion: no reflex
    assert p.reflex_torque(-0.2) == 0.0          # slow extension: below threshold
    assert p.reflex_torque(-0.8) == pytest.approx(1.0 * 0.5)
    assert Patient("fast", np.random.default_rng(0), 0.5, 1.0, load_config()).reflex_torque(-0.8) == 0.0


def test_reflex_type_makes_oracle_lag_in_extension():
    env = FingerEnv(mode="therapy", sigma_override=0.0)
    env.freeze_effort = True
    errs = {}
    for ptype in ("fast", "reflex"):
        obs, info = env.reset(seed=0, options={"patient_type": ptype, "c": 0.5, "u": 1.0})
        done, e = False, []
        while not done:
            a = 1.0 - info["u"] * info["c_eff"]
            obs, _, done, _, info = env.step(np.array([2 * a - 1], dtype=np.float32))
            e.append(abs(info["e_n"]) * 60)
        errs[ptype] = np.mean(e)
    assert errs["reflex"] > errs["fast"] + 1.0
