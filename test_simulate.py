import numpy as np
import pytest

from simulate import Params, simulate

FAST = dict(n=400_000)


def test_reproducible_with_same_seed():
    assert simulate(Params(**FAST)) == simulate(Params(**FAST))


def test_rmse_and_error_correlation_match_inputs():
    r = simulate(Params(**FAST))
    assert r["rmse_a"] == pytest.approx(3.0, abs=0.02)
    assert r["rmse_b"] == pytest.approx(2.5, abs=0.02)
    assert r["rmse_improvement"] == pytest.approx(1 - 2.5 / 3.0, abs=0.01)
    assert r["error_correlation"] == pytest.approx(0.96, abs=0.005)


def test_value_ordering_and_significance():
    r = simulate(Params(**FAST))
    assert r["value_a"] < r["value_b"] < r["value_oracle"]
    assert r["value_gain"] > 5 * r["value_gain_se"]


def test_headline_pattern():
    r = simulate(Params(**FAST))
    near, far = r["zones"][0], r["zones"][3]
    assert 0.04 < r["decisions_changed"] < 0.10
    assert near["share_of_value_gain"] > 0.65
    assert far["share_of_sq_error_reduction"] > 0.50
    assert far["share_decisions_changed"] < 0.005


def test_shares_sum_to_one():
    r = simulate(Params(**FAST))
    for key in ("share_of_cases", "share_of_value_gain", "share_of_sq_error_reduction"):
        assert sum(z[key] for z in r["zones"]) == pytest.approx(1.0, abs=1e-9)
    assert sum(r["profile"]["value_gain_share"]) == pytest.approx(1.0, abs=1e-3)


def test_profile_consistent_with_zones():
    r = simulate(Params(**FAST))
    mid = (np.array(r["profile"]["edges"][:-1]) + np.array(r["profile"]["edges"][1:])) / 2
    val = np.array(r["profile"]["value_gain_share"])
    assert val[np.abs(mid) < 1].sum() == pytest.approx(r["zones"][0]["share_of_value_gain"], abs=0.02)


def test_identical_models_change_nothing():
    r = simulate(Params(sd_b=3.0, rho=1.0, **FAST))
    assert r["decisions_changed"] == 0.0
    assert r["value_gain"] == 0.0


def test_lower_correlation_changes_more_decisions():
    hi = simulate(Params(rho=0.96, **FAST))["decisions_changed"]
    lo = simulate(Params(rho=0.60, **FAST))["decisions_changed"]
    assert lo > hi


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        simulate(Params(rho=1.2, **FAST))
    with pytest.raises(ValueError):
        simulate(Params(sd_b=-1.0, **FAST))
    with pytest.raises(ValueError):
        simulate(Params(n=0))


@pytest.mark.parametrize("kw", [dict(rho=0.6), dict(sd_b=2.0), dict(threshold=4.0), dict(shrink=True)])
def test_concentration_robust_to_other_settings(kw):
    r = simulate(Params(**FAST, **kw))
    assert r["value_gain"] > 0
    assert r["zones"][0]["share_of_value_gain"] > 0.5
