import numpy as np

from envs.trajectory import Trajectory


def test_endpoints_and_target():
    tr = Trajectory()
    th, _, _, _ = tr.ref(np.array([0.0, 2.0, 4.0]))
    assert abs(th[0]) < 1e-12
    assert abs(th[1] - tr.theta_tgt) < 1e-12
    assert abs(th[2]) < 1e-12


def test_velocity_zero_at_turning_points():
    tr = Trajectory()
    _, thd, _, _ = tr.ref(np.array([0.0, 2.0, 4.0]))
    assert np.all(np.abs(thd) < 1e-9)


def test_peak_torque_in_range():
    tr = Trajectory()
    t = np.linspace(0, tr.T_rep, 4000, endpoint=False)
    tau = tr.ref(t)[3]
    assert 0.50 <= tau.max() <= 0.56


def test_numerical_derivative_matches_analytic():
    tr = Trajectory()
    t = np.linspace(0.05, 3.95, 800)
    h = 1e-5
    num = (tr.ref(t + h)[0] - tr.ref(t - h)[0]) / (2 * h)
    ana = tr.ref(t)[1]
    # the turning point at t = 2 s is skipped by the grid being smooth there; the profile is C2
    assert np.max(np.abs(num - ana)) < 1e-3


def test_periodic_over_repetitions():
    tr = Trajectory()
    t = np.array([0.3, 1.7, 2.9])
    assert np.allclose(tr.ref(t)[0], tr.ref(t + 4.0)[0])
    assert np.allclose(tr.ref(t)[3], tr.ref(t + 16.0)[3])
