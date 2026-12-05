"""Run a synthetic KRW portfolio with baseline, stress, and view scenarios."""

import argparse
from pathlib import Path

import pandas as pd

from findash import (
    Bond, Cash, ETF, Equation, Equity, Financing, Future, Household, Option,
    QuantGAN, Vasicek, View, annual_log_drift, intervene, optimize_target,
    payoff_matrix, simulate, soft_views, terminal,
)


def run(use_gan: bool = False, count: int = 1500) -> pd.DataFrame:
    """Run the end-to-end example and return one summary row per scenario set."""
    spots = pd.Series({"equity": 100.0, "index": 100.0})
    volatility = pd.Series({"equity": 0.22, "index": 0.17})
    years = 1.0
    drift = annual_log_drift(spots, pd.Series({"equity": 108.0, "index": 106.0}), volatility, years)
    labels = ["equity", "index", "rate"]
    correlation = pd.DataFrame(
        [[1.0, 0.75, -0.25], [0.75, 1.0, -0.20], [-0.25, -0.20, 1.0]],
        index=labels, columns=labels,
    )
    gan = None
    if use_gan:
        history = pd.read_csv(Path(__file__).with_name("synthetic_monthly_log_returns.csv"))
        gan = QuantGAN(window=12, channels=8).fit(
            history[["equity", "index"]], dt_years=1 / 12, epochs=3
        )

    baseline = terminal(simulate(
        spots, drift, volatility, Vasicek(0.032, 0.030, 0.8, 0.010),
        correlation, years=years, count=count, gan=gan,
    ))
    stress = intervene(baseline, {
        "equity": Equation({"rate": -750.0}),
        "index": Equation({"rate": -450.0}),
    }, {"rate": 0.045})
    views = soft_views(baseline, [View({"index": 1.0}, target=112.0, uncertainty=12.0)])

    instruments = {
        "equity": Equity("equity", cost=100.0, dividend=1.0),
        "KTB duration ETF": Bond(cost=100.0, initial_yield=0.032, duration=7.3,
                                 convexity=67.0, annual_carry=0.027),
        "index ETF": ETF("index", cost=100.0, initial_index=100.0, annual_fee=0.002),
        "put": Option("index", strike=95.0, premium=4.0, kind="put"),
        "future": Future("index", entry=101.0, cost=20.0),
        "cash": Cash(annual_rate=0.022),
    }
    household = Household(
        equity=10_000_000,
        cash_flows=pd.Series([800_000, -1_200_000, 700_000, 900_000],
                             index=[0.25, 0.5, 0.75, 1.0]),
        human_capital_discount=0.04,
        human_capital_advance=0.5,
        liquidity_reserve=450_000,
    )
    summaries = {}
    for label, states, weights in [
        ("baseline", baseline, None), ("do(rate=4.5%)", stress, None),
        ("soft index view", baseline, views),
    ]:
        values = payoff_matrix(states, instruments, years)
        solution = optimize_target(
            values, household, Financing(0.04), years=years, target=12_150_000,
            confidence=0.90, max_loan_ratio=0.15, weights=weights,
            mean_floor=11_940_000,
            allocation_caps={"put": 0.04, "future": 0.05},
        )
        summaries[label] = {
            "mean_wealth_KRW": solution.mean_wealth,
            "target_hit_probability": solution.target_hit_probability,
            "CVaR_shortfall_KRW": solution.cvar_shortfall,
            "mean_bond_ETF_return": float(values["KTB duration ETF"] @ solution.probabilities - 1),
            "loan_KRW": solution.loan,
            "loan_ratio": solution.loan_ratio,
            **solution.allocation.to_dict(),
        }
    return pd.DataFrame.from_dict(summaries, orient="index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gan", action="store_true", help="Train the optional CPU GAN")
    parser.add_argument("--count", type=int, default=1500)
    args = parser.parse_args()
    print(run(args.gan, args.count).round(4).to_string())
