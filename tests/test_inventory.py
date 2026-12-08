"""Inventory maths and the policy simulator."""
import numpy as np
import pandas as pd
import pytest

from retail.inventory import policy as pol
from retail.inventory.replenish import supplier_group
from retail.inventory.simulate import SeriesInputs, simulate_series


def test_z_value():
    assert pol.z_value(0.95) == pytest.approx(1.645, abs=1e-3)


def test_safety_stock_formula():
    # L=7 calendar days -> 6 demand days; sigma_d=2; no lead-time variability -> z*sqrt(6*4)
    ss = pol.safety_stock(1.645, 10, 2, 7, 0)
    assert ss == pytest.approx(1.645 * np.sqrt(6 * 4))
    # lead-time variability adds mu^2 * sigma_L^2
    assert pol.safety_stock(1.645, 10, 2, 7, 7) > ss
    assert pol.safety_stock(1.645, 10, 0, 7, 0) == 0


def test_reorder_point_and_order_up_to():
    ss = 5
    assert pol.reorder_point(7, 7, ss) == pytest.approx(7 * 6 + 5)
    assert pol.order_up_to(7, 7, 7, ss) == pytest.approx(7 * 12 + 5)


def test_normal_loss_known_value():
    assert pol.normal_loss(0) == pytest.approx(0.39894, abs=1e-4)


def test_stockout_probability_monotonic():
    p = pol.stockout_probability([0, 50, 100, 200], 100, 20)
    assert np.all(np.diff(p) < 0) and p[2] == pytest.approx(0.5)


def test_expected_shortage_zero_when_stock_is_huge():
    assert pol.expected_shortage(10_000, 100, 10) == pytest.approx(0, abs=1e-6)


def test_eoq():
    assert pol.eoq(1000, 15, 2, 0.25) == pytest.approx(np.sqrt(2 * 1000 * 15 / 0.5))


def test_risk_bands():
    assert list(pol.risk_band([0.1, 0.3, 0.7])) == ["Low", "Medium", "High"]


def test_supplier_assignment_deterministic_and_balanced():
    groups = {"A": {"share": 0.5}, "B": {"share": 0.35}, "C": {"share": 0.15}}
    assert supplier_group("85123A", groups) == supplier_group("85123A", groups)
    shares = pd.Series([supplier_group(f"{i:05d}", groups) for i in range(4000)]).value_counts(normalize=True)
    assert shares["A"] == pytest.approx(0.5, abs=0.05) and shares["C"] == pytest.approx(0.15, abs=0.05)


def _inputs(demand):
    n = len(demand)
    return SeriesInputs(dates=np.arange("2011-10-15", n, dtype="datetime64[D]") if False else
                        np.array(pd.date_range("2011-10-15", periods=n).values.astype("datetime64[D]")),
                        is_open=np.ones(n, int), demand=np.array(demand, float), forecast=np.array(demand, float),
                        p90=np.array(demand, float) * 1.3, fold_end=np.full(n, n - 1), price=5.0, unit_cost=2.75,
                        lead_mean=5, lead_std=1, hist_mu=float(np.mean(demand)), hist_sigma=float(np.std(demand)))


@pytest.mark.parametrize("policy", ["sQ_static", "RS_static", "RS_forecast", "RS_p90"])
def test_simulation_conserves_units(policy):
    rng = np.random.default_rng(0)
    x = _inputs(rng.poisson(10, 56))
    r = simulate_series(x, policy)
    t = r["trajectory"]
    assert (t.on_hand >= -1e-9).all()                                  # stock never negative
    assert np.allclose(t.sold + t.lost, t.demand)                      # every unit is sold or lost
    assert 0 <= r["fill_rate"] <= 1


def test_supplier_delay_hurts_service():
    rng = np.random.default_rng(1)
    x = _inputs(rng.poisson(10, 56))
    base = simulate_series(x, "RS_static", seed=3)
    late = simulate_series(x, "RS_static", seed=3, lead_shift=np.full(56, 10))
    assert late["fill_rate"] <= base["fill_rate"]
