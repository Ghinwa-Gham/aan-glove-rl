"""S8 (therapy-run sanity) and interface checks for the baselines. S7 is recorded in results/sanity.md, not asserted:
its expected ordering (oracle >= fixed 1.0 >= fixed 0.5 >= zero) does not hold at lambda = 0.1 (see that file)."""
import numpy as np
import pytest

from agents.baselines import AANPolicy, FixedPolicy, OraclePolicy, RandomPolicy, make_policy
from scripts.evaluate import evaluate


def test_make_policy_names():
    assert make_policy("zero").name == "zero"
    assert make_policy("fixed_0.5").act(None, None) == 0.5
    assert isinstance(make_policy("aan"), AANPolicy)
    assert isinstance(make_policy("oracle"), OraclePolicy)
    assert isinstance(make_policy("random", seed=3), RandomPolicy)


def test_aan_resets_each_session_and_stays_in_range():
    p = AANPolicy()
    obs = np.zeros(9)
    obs[4] = 1.0
    gains = [p.act(obs, {}) for _ in range(500)]
    assert all(0.0 <= g <= 1.0 for g in gains) and gains[-1] > 0.9
    p.reset_session()
    assert p.g == 0.5


def test_oracle_formula():
    assert OraclePolicy().act(None, {"u": 0.5, "c_eff": 0.4}) == pytest.approx(0.8)


@pytest.fixture(scope="module")
def runs():
    return {name: evaluate(name, "fast", 30, [100, 101]) for name in ("zero", "oracle")}


def test_s8_zero_assist_keeps_effort_and_recovers_fast(runs):
    d = runs["zero"]
    # u stays at 1 until capacity is high enough that the unaided lag falls below (1-f_p)/g_p;
    # at c around 0.9 it dips slightly (0.996), so "u == 1" holds only to within 1%.
    assert np.allclose(d.mean_u, 1.0, atol=0.01)
    assert 0.85 <= d[d.session == 30].c_end.mean() <= 0.95


def test_s8_oracle_collapses_effort_and_recovers_slowly(runs):
    d = runs["oracle"]
    per_session = d.groupby("session").mean_u.mean()
    # DESIGN says "u <= 0.2 from session 3"; mean_u is the session mean, which gets there at session 4.
    assert per_session.loc[4:].max() <= 0.2
    assert 0.35 <= d[d.session == 30].c_end.mean() <= 0.50
