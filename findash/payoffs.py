"""Evaluate terminal instrument values and financing on a common horizon."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _price(scenarios: pd.DataFrame, factor: str) -> pd.Series:
    prices = scenarios[factor]
    if not np.isfinite(prices).all() or (prices < 0).any():
        raise ValueError(f"{factor} must contain nonnegative finite prices")
    return prices


@dataclass(frozen=True)
class Equity:
    """Value a share with a known terminal-equivalent dividend per share."""

    factor: str
    cost: float
    dividend: float = 0.0

    def terminal_value(self, scenarios: pd.DataFrame, years: float) -> pd.Series:
        """Return the terminal share price plus dividend."""
        return _price(scenarios, self.factor) + self.dividend


@dataclass(frozen=True)
class Bond:
    """Approximate a bond or bond fund with modified duration and convexity."""

    cost: float
    initial_yield: float
    duration: float
    convexity: float
    annual_carry: float = 0.0
    factor: str = "rate"

    def terminal_value(self, scenarios: pd.DataFrame, years: float) -> pd.Series:
        """Return price plus linear carry, using a decimal yield change."""
        change = scenarios[self.factor] - self.initial_yield
        ratio = 1 - self.duration * change + 0.5 * self.convexity * change**2
        if (ratio < 0).any():
            raise ValueError("Negative duration-convexity price: use smaller shocks or full repricing")
        return self.cost * (ratio + self.annual_carry * years)


@dataclass(frozen=True)
class ETF:
    """Fund that tracks a price or total-return index with an annual expense drag."""

    factor: str
    cost: float
    initial_index: float
    annual_fee: float = 0.0
    distribution: float = 0.0

    def terminal_value(self, scenarios: pd.DataFrame, years: float) -> pd.Series:
        """Return tracked NAV less fee drag plus any separate distribution."""
        if self.initial_index <= 0 or self.annual_fee < 0:
            raise ValueError("ETF needs a positive starting index and nonnegative annual fee")
        return self.cost * _price(scenarios, self.factor) / self.initial_index * np.exp(
            -self.annual_fee * years
        ) + self.distribution


@dataclass(frozen=True)
class Option:
    """Long European call or put that expires at the simulation horizon."""

    factor: str
    strike: float
    premium: float
    kind: str = "call"
    multiplier: float = 1.0

    @property
    def cost(self) -> float:
        """Return the full premium per contract."""
        return self.premium * self.multiplier

    def terminal_value(self, scenarios: pd.DataFrame, years: float) -> pd.Series:
        """Return the cash-settled intrinsic value."""
        if self.kind not in {"call", "put"} or self.strike < 0 or self.multiplier <= 0:
            raise ValueError("Specify a call or put with nonnegative strike and positive multiplier")
        price = _price(scenarios, self.factor)
        intrinsic = price - self.strike if self.kind == "call" else self.strike - price
        return intrinsic.clip(lower=0) * self.multiplier


@dataclass(frozen=True)
class Future:
    """Fully return initial collateral and settle a horizon-expiry futures position."""

    factor: str
    entry: float
    cost: float
    multiplier: float = 1.0
    direction: int = 1

    def terminal_value(self, scenarios: pd.DataFrame, years: float) -> pd.Series:
        """Return collateral plus signed price variation across the holding period."""
        if self.direction not in {-1, 1} or self.multiplier <= 0:
            raise ValueError("Future needs direction ±1 and a positive multiplier")
        return self.cost + self.direction * (_price(scenarios, self.factor) - self.entry) * self.multiplier


@dataclass(frozen=True)
class Cash:
    """Represent a cash sleeve earning a continuously compounded annual rate."""

    annual_rate: float = 0.0
    cost: float = 1.0

    def terminal_value(self, scenarios: pd.DataFrame, years: float) -> pd.Series:
        """Return the accumulated cash balance per initial unit."""
        return pd.Series(self.cost * np.exp(self.annual_rate * years), index=scenarios.index)


@dataclass(frozen=True)
class Financing:
    """Model fixed-rate interest-only debt with principal due at the horizon."""

    annual_rate: float

    def interest_factor(self, years: float) -> float:
        """Return simple annual interest accrued per unit of principal."""
        if not np.isfinite([self.annual_rate, years]).all() or min(self.annual_rate, years) < 0:
            raise ValueError("Financing rate and elapsed years must be finite and nonnegative")
        factor = self.annual_rate * years
        if not np.isfinite(factor):
            raise ValueError("Accrued interest factor is too large")
        return factor

    def repayment(self, principal: float, years: float) -> float:
        """Return principal plus nominal interest paid over the term."""
        if not np.isfinite(principal) or principal < 0:
            raise ValueError("Principal must be finite and nonnegative")
        return principal * (1 + self.interest_factor(years))


def payoff_matrix(
    scenarios: pd.DataFrame, instruments: dict, years: float
) -> pd.DataFrame:
    """Return terminal value per currency unit allocated to each instrument."""
    if not len(scenarios) or not instruments or not np.isfinite(years) or years <= 0:
        raise ValueError("Require scenarios, instruments, and a positive horizon")
    if not scenarios.index.is_unique or not scenarios.columns.is_unique:
        raise ValueError("Scenario identifiers and columns must be unique")
    result = {}
    for name, instrument in instruments.items():
        if not np.isfinite(instrument.cost) or instrument.cost <= 0:
            raise ValueError(f"{name} must require positive initial capital")
        result[name] = instrument.terminal_value(scenarios, years) / instrument.cost
    matrix = pd.DataFrame(result, index=scenarios.index)
    if not np.isfinite(matrix).all().all():
        raise ValueError("Payoff matrix must be finite")
    return matrix


def portfolio_payoff(
    payoffs: pd.DataFrame,
    allocation: pd.Series,
    financing: Financing,
    *,
    years: float,
    loan: float = 0.0,
) -> pd.DataFrame:
    """Evaluate a fully invested allocation before adding external household cash.

    Net terminal proceeds subtract total debt service. P&L subtracts initial
    equity as well. Omitted positions are treated as zero allocations.
    """
    if (
        not payoffs.columns.is_unique or not allocation.index.is_unique
        or not allocation.index.isin(payoffs.columns).all()
        or not np.isfinite(allocation).all() or (allocation < 0).any()
        or not np.isfinite(payoffs).all().all()
    ):
        raise ValueError("Provide finite payoffs and nonnegative amounts for known instruments")
    capital = float(allocation.sum())
    service = financing.repayment(loan, years)
    if loan > capital:
        raise ValueError("Loan cannot exceed the invested amount")
    gross = payoffs @ allocation.reindex(payoffs.columns, fill_value=0)
    net = gross - service
    return pd.DataFrame({
        "gross_terminal": gross,
        "net_terminal": net,
        "pnl": net - (capital - loan),
    })
