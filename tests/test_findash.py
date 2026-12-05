"""Verify units, interventions, instrument accounting, and end-to-end execution."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from findash import (
    Bond, Cash, ETF, Equation, Equity, Financing, Future, Household, Option, QuantGAN,
    Vasicek, View, annual_log_drift, intervene, optimize_target, payoff_matrix,
    portfolio_payoff, simulate, soft_views, terminal,
)


def market():
    """Return one asset and correlated annual short-rate model inputs."""
    spots = pd.Series({"stock": 100.0})
    vol = pd.Series({"stock": 0.2})
    drift = annual_log_drift(spots, pd.Series({"stock": 110.0}), vol, 1)
    corr = pd.DataFrame([[1.0, -0.6], [-0.6, 1.0]],
                        index=["stock", "rate"], columns=["stock", "rate"])
    return spots, drift, vol, Vasicek(.03, .04, 1.5, .012), corr


def test_vasicek_exact_moments_and_correlated_shocks():
    args = market()
    paths = simulate(*args, steps=1, count=30_000, seed=20)
    end = terminal(paths)
    decay, std, overlap = args[3].coefficients(1.0)
    assert paths.xs(0, level="step")["rate"].eq(.03).all()
    assert end.rate.mean() == pytest.approx(.04 - .01 * decay, abs=0.00015)
    assert end.rate.std() == pytest.approx(std, rel=.025)
    assert np.corrcoef(np.log(end.stock), end.rate)[0, 1] == pytest.approx(-.6 * overlap, abs=.018)
    assert end.stock.mean() == pytest.approx(110, abs=.5)
    assert Vasicek(0, 0, 0, .02).coefficients(.25) == (1, .01, 1)


def test_do_propagates_and_views_preserve_states():
    data = pd.DataFrame({"rate": [.02, .04], "stock": [110., 90.], "index": [120., 80.]})
    equations = {"stock": Equation({"rate": -1000}), "index": Equation({"stock": 2})}
    snapshot = data.copy()
    shifted = intervene(data, equations, {"rate": .05})
    np.testing.assert_allclose(shifted, [[.05, 80, 60], [.05, 80, 60]])
    both = intervene(data, equations, {"rate": .05, "stock": 100})
    assert both["index"].tolist() == [100, 100]
    posterior = soft_views(data, [View({"stock": 1}, 110, 10)])
    assert posterior.iloc[0] > .85 and posterior.sum() == pytest.approx(1)
    pd.testing.assert_frame_equal(data, snapshot)
    with pytest.raises(ValueError, match="acyclic"):
        intervene(data, {"stock": Equation({"index": 1}), "index": Equation({"stock": 1})}, {})


def test_instrument_values_and_net_financing():
    states = pd.DataFrame({"stock": [80., 120.], "rate": [.04, .02]})
    assets = {
        "stock": Equity("stock", 100, 1),
        "bond": Bond(100, .03, 7, 50, .02),
        "ETF": ETF("stock", 50, 100, 0, 1),
        "put": Option("stock", 100, 5, "put", 2),
        "call": Option("stock", 100, 5),
        "short_future": Future("stock", 100, 25, 2, -1),
        "cash": Cash(.01),
    }
    values = payoff_matrix(states, assets, 1)
    np.testing.assert_allclose(values.iloc[0], [.81, .9525, .82, 4, 0, 2.6, np.exp(.01)])
    np.testing.assert_allclose(values.iloc[1], [1.21, 1.0925, 1.22, 0, 4, -.6, np.exp(.01)])
    pnl = portfolio_payoff(values, pd.Series({"stock": 100}), Financing(.05), years=1, loan=20)
    np.testing.assert_allclose(pnl.net_terminal, [60, 100])
    np.testing.assert_allclose(pnl.pnl, [-20, 20])


def test_optimizer_borrowing_binding_checkpoint():
    gross = pd.DataFrame({"asset": [1.2, 1.2]})
    home = Household(100, pd.Series([.5, 19.5], index=[.5, 1.0]), human_capital_advance=1)
    result = optimize_target(gross, home, Financing(.1), years=1, target=145,
                             max_loan_ratio=.5)
    assert result.loan == pytest.approx(10, abs=2e-6)
    assert result.loan_ratio == pytest.approx(10 / 110)
    assert result.cash_flow_ledger.cash_after_interest.iloc[0] == pytest.approx(0, abs=1e-6)
    assert result.cvar_shortfall == pytest.approx(4)
    assert result.mean_wealth == pytest.approx(141)


def test_weighted_cvar_and_human_capital_ceiling():
    values = pd.DataFrame({"asset": [.5, 1, 1.5]}, index=["bad", "mid", "good"])
    probs = pd.Series({"good": .5, "mid": .45, "bad": .05})
    result = optimize_target(values, Household(100), Financing(0), years=1,
                             target=100, weights=probs, confidence=.9)
    assert result.cvar_shortfall == pytest.approx(25)
    assert result.target_hit_probability == pytest.approx(.95)
    home = Household(100, pd.Series([20], index=[1.]), .1, .25)
    result = optimize_target(pd.DataFrame({"asset": [1.3]}), home, Financing(0),
                             years=1, target=200, max_loan_ratio=.5)
    assert result.loan == pytest.approx(5 * np.exp(-.1))
    with pytest.raises(ValueError, match="exhaust"):
        optimize_target(values, Household(100, pd.Series([-1], index=[1.])),
                        Financing(0), years=1, target=100)


def test_synthetic_example_smoke():
    example = Path(__file__).resolve().parents[1] / "examples" / "demo.py"
    spec = importlib.util.spec_from_file_location("demo", example)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    result = demo.run(count=400)
    assert result.shape == (3, 12)
    assert np.isfinite(result).all().all()
    assert result["mean_bond_ETF_return"].nunique() == 3


def test_optional_cpu_gan():
    pytest.importorskip("torch")
    data = pd.DataFrame({"stock": np.random.default_rng(5).normal(0, .04, 50)})
    model = QuantGAN(window=4, channels=4).fit(data, dt_years=1/12, epochs=1, batch_size=64)
    sample = model.sample(3, 12, seed=15)
    assert sample.shape == (3, 12, 1)
    np.testing.assert_allclose(sample, model.sample(3, 12, seed=15))
    paths = simulate(*market(), count=3, gan=model)
    assert paths.shape == (39, 2)
    assert np.isfinite(paths).all().all()
