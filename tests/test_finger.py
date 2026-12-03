import numpy as np
import pytest

from envs.finger import Finger, run_repetition


def max_err_deg(uc, a, k_true=None):
    _, th, th_ref = run_repetition(uc, a, k_true=k_true)
    return np.rad2deg(np.abs(th_ref - th)).max()


def test_open_loop_healthy_tracks_reference():
    assert max_err_deg(1.0, 0.0) < 0.1


def test_half_torque_gives_half_amplitude():
    _, th, th_ref = run_repetition(0.5, 0.0)
    assert np.rad2deg(np.abs(0.5 * th_ref - th)).max() < 0.1


@pytest.mark.parametrize("uc", [0.0, 0.3, 0.7])
def test_oracle_gain_tracks_reference(uc):
    assert max_err_deg(uc, 1.0 - uc) < 0.1


def test_full_assist_on_capable_patient_overshoots():
    _, th, th_ref = run_repetition(1.0, 1.0)
    assert np.rad2deg((th_ref - th)).min() < -5.0   # negative = overshoot (DESIGN 3.1 item 1)


def test_joint_stops_hold():
    f = Finger()
    for _ in range(2000):
        f.substep(+5.0)
    assert f.theta <= f.th_max + 1e-12 and f.theta_dot == 0.0
    for _ in range(4000):
        f.substep(-5.0)
    assert f.theta >= f.th_min - 1e-12
