"""Sanity tests S1-S6, S10-S12 from DESIGN.md section 6 (S7-S9 need baselines / a trained policy)."""
import time

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from envs.config import load_config
from envs.finger_env import FingerEnv

CFG = load_config()
NON_SPASTIC = list(CFG["env"]["train_types"])   # held-out types (spastic, reflex) have extra plant effects


def run_episode(env, policy, seed=0, options=None):
    """policy(obs, info) -> gain a in [0, 1]. Returns (infos, total base return)."""
    obs, info = env.reset(seed=seed, options=options)
    infos, ret, done = [], 0.0, False
    while not done:
        a = policy(obs, info)
        obs, r, done, trunc, info = env.step(np.array([2 * a - 1], dtype=np.float32))
        infos.append(info)
        ret += info["r_base"]
    return infos, ret


def mean_abs_err_deg(infos):
    return np.mean([abs(i["e_n"]) for i in infos]) * 60.0


def test_s1_check_env_and_length():
    env = FingerEnv()
    check_env(env)
    infos, _ = run_episode(env, lambda o, i: 0.5)
    assert len(infos) == 400
    obs, _ = FingerEnv().reset(seed=0)
    assert obs.dtype == np.float32 and obs.shape == (9,) and not obs.any()


def test_s1_terminated_not_truncated():
    env = FingerEnv()
    env.reset(seed=0)
    for _ in range(400):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
    assert term is True and trunc is False


def test_s2_determinism():
    def rollout(seed):
        env = FingerEnv()
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        out = []
        for _ in range(400):
            obs, r, *_ = env.step(env.action_space.sample())
            out.append((obs.copy(), r))
        return out

    a, b = rollout(3), rollout(3)
    assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b))
    c = rollout(4)
    assert not all(np.array_equal(x[0], y[0]) for x, y in zip(a, c))


def test_s3_open_loop_healthy():
    env = FingerEnv(mode="therapy", sigma_override=0.0)
    env.freeze_effort = True      # without it, effort drifts down because there is no error (slacking)
    infos, _ = run_episode(env, lambda o, i: 0.0,
                           options={"patient_type": "fast", "c": 1.0, "u": 1.0})
    assert max(abs(i["e_n"]) for i in infos) * 60 < 0.1
    assert all(infos[-1]["rep_successes"])


def test_s4_impaired_no_assist():
    env = FingerEnv(mode="therapy", sigma_override=0.0)
    infos, _ = run_episode(env, lambda o, i: 0.0,
                           options={"patient_type": "fast", "c": 0.5, "u": 1.0})
    assert 13 < mean_abs_err_deg(infos) < 17
    assert not any(infos[-1]["rep_successes"])
    assert infos[-1]["u"] == 1.0


@pytest.mark.parametrize("ptype", NON_SPASTIC)
def test_s5_oracle(ptype):
    env = FingerEnv(mode="therapy")
    f_p = CFG["patient_types"][ptype]["f_p"]
    infos, _ = run_episode(
        env, lambda o, i: float(np.clip(1.0 - i["u"] * i["c_eff"], 0, 1)),
        options={"patient_type": ptype, "c": 0.5, "u": 1.0})
    assert all(infos[-1]["rep_successes"])
    assert mean_abs_err_deg(infos) < 2.0
    assert infos[-1]["u"] == pytest.approx(max(0.1, f_p**5), abs=0.05)


@pytest.mark.parametrize("ptype", NON_SPASTIC)
def test_s6_full_assist_on_zero_capacity(ptype):
    env = FingerEnv(mode="therapy")
    f_p = CFG["patient_types"][ptype]["f_p"]
    infos, _ = run_episode(env, lambda o, i: 1.0, options={"patient_type": ptype, "c": 0.0, "u": 1.0})
    assert all(infos[-1]["rep_successes"])
    assert infos[-1]["u"] == pytest.approx(max(0.1, f_p**5), abs=0.05)


def test_s10_reward_scale():
    env = FingerEnv(lam=0.1)
    rng = np.random.default_rng(0)
    returns, step_r = [], []
    for ep in range(100):
        obs, _ = env.reset(seed=ep)
        done, ret = False, 0.0
        while not done:
            obs, r, done, _, info = env.step(rng.uniform(-1, 1, size=1).astype(np.float32))
            ret += r
            if env.step_idx % env.steps_per_rep != 0:
                step_r.append(r)
        returns.append(ret)
    assert min(step_r) >= -1.2 and max(step_r) <= 0.0
    assert -200 <= min(returns) and max(returns) <= 15


def test_s11_speed():
    env = FingerEnv()
    env.reset(seed=0)
    n, t0 = 0, time.perf_counter()
    while n < 4000:
        _, _, done, _, _ = env.step(env.action_space.sample())
        n += 1
        if done:
            env.reset()
    rate = n / (time.perf_counter() - t0)
    assert rate >= 3000, f"{rate:.0f} steps/s"


def test_s12_spastic_mismatch_lag():
    env = FingerEnv(mode="therapy", sigma_override=0.0)
    env.freeze_effort = True
    infos, _ = run_episode(env, lambda o, i: 0.5,
                           options={"patient_type": "spastic", "c": 0.5, "u": 1.0})
    lag = mean_abs_err_deg(infos)
    print(f"S12 mean lag: {lag:.2f} deg")
    assert 4.0 < lag < 8.0
