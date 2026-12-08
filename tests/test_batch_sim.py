"""The batched simulator must reproduce the original environment exactly when there is no noise."""
import numpy as np

from agents.baselines import AANPolicy
from envs.batch_sim import BatchTherapy, type_params
from envs.config import load_config
from envs.finger_env import FingerEnv


def _original(ptype, multiplier, sessions):
    cfg = load_config()
    cfg["patient_types"][ptype]["sigma_tau"] = 0.0
    env = FingerEnv(cfg, mode="therapy")
    obs, info = env.reset(seed=0, options={"patient_type": ptype, "c": 0.3, "u": 1.0})
    aan, out = AANPolicy(), []
    for s in range(sessions):
        if s:
            obs, info = env.reset()
        aan.reset_session()
        done, gains = False, []
        while not done:
            a = float(np.clip(multiplier * aan.act(obs, info), 0, 1))
            obs, _, done, _, info = env.step(np.array([2 * a - 1], dtype=np.float32))
            gains.append(a)
        out.append((info["c_next"], info["u"], np.mean(info["rep_successes"]), np.mean(gains)))
    return out


def _batched(ptype, multiplier, sessions):
    cfg = load_config()
    sim = BatchTherapy(1, cfg)
    p = type_params(cfg, ptype, 1)
    p["sigma_tau"][:] = 0.0
    sim.set_patients(p, 0.3, 1.0)
    rng = np.random.default_rng(0)
    out = []
    for _ in range(sessions):
        st = sim.run_session(multiplier, rng)
        out.append((st["c_end"][0], st["u_end"][0], st["success_rate"][0], st["mean_a"][0]))
    return out


def test_batch_matches_original_noise_free():
    for ptype, m in (("fast", 1.0), ("fatigue", 0.4), ("spastic", 0.8), ("reflex", 0.6)):
        o, b = _original(ptype, m, 2), _batched(ptype, m, 2)
        assert np.allclose(np.array(o), np.array(b), atol=1e-9), (ptype, o, b)
