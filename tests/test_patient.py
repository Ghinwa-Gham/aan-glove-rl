import numpy as np
import pytest

from envs.config import load_config
from envs.patient import Patient, sample_training_patient

CFG = load_config()


def make(ptype, c=0.3, u=1.0, seed=0):
    return Patient(ptype, np.random.default_rng(seed), c, u, CFG)


@pytest.mark.parametrize("ptype", list(CFG["patient_types"]))
def test_full_assist_decays_effort_geometrically(ptype):
    p = make(ptype)
    for _ in range(5):
        p.end_repetition(0.0)
    assert p.u == pytest.approx(max(CFG["patient"]["u_min"], CFG["patient_types"][ptype]["f_p"] ** 5), abs=1e-9)


def test_large_error_saturates_effort():
    p = make("fast", u=0.5)
    for _ in range(5):
        p.end_repetition(0.5)
    assert p.u == 1.0


def test_effort_floor():
    p = make("slow")
    for _ in range(100):
        p.end_repetition(0.0)
    assert p.u == CFG["patient"]["u_min"]


def test_recovery_fast_engaged_patient():
    p = make("fast")
    for _ in range(30):
        p.u_hist = [1.0] * 5
        p.end_session()
    assert 0.88 <= p.c <= 0.92


def test_recovery_slacking_is_slower():
    results = []
    for ub in (1.0, 0.3, 0.1):
        p = make("fast")
        for _ in range(30):
            p.u_hist = [ub] * 5
            p.end_session()
        results.append(p.c)
    assert results[0] > results[1] > results[2]
    assert results[1] == pytest.approx(0.61, abs=0.02)
    assert results[2] == pytest.approx(0.40, abs=0.02)


def test_plateau_never_exceeds_cap():
    p = make("plateau")
    for _ in range(200):
        p.u_hist = [1.0] * 5
        p.end_session()
    assert p.c <= 0.7 + 1e-9


def test_fatigue_reduces_effective_capacity():
    p = make("fatigue", c=1.0)
    assert p.c_eff(p.T_episode) == pytest.approx(0.6)


def test_predict_recovery_does_not_mutate():
    p = make("fast")
    p.u_hist = [1.0] * 5
    c_pred = p.predict_recovery()
    assert p.c == 0.3 and len(p.u_hist) == 5
    assert p.end_session()[1] == pytest.approx(c_pred)


def test_freeze_effort_hook():
    p = make("fast")
    p.freeze_effort = True
    p.end_repetition(0.0)
    assert p.u == 1.0


def test_training_sampler_never_returns_spastic():
    rng = np.random.default_rng(1)
    for _ in range(300):
        p = sample_training_patient(rng, CFG)
        assert p.ptype != "spastic"
        assert 0.2 <= p.c <= p.p["c_max"] and 0.5 <= p.u <= 1.0
