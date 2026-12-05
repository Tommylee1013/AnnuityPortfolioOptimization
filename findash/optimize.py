"""Optimize target wealth under leverage and household liquidity constraints."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

from .causal import probabilities
from .payoffs import Financing


@dataclass(frozen=True)
class Household:
    """Specify initial investable equity and dated nominal free cash flows."""

    equity: float
    cash_flows: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    human_capital_discount: float = 0.0
    human_capital_advance: float = 0.0
    liquidity_reserve: float = 0.0

    def schedule(self, years: float) -> pd.Series:
        """Return sorted flows with at least one checkpoint at the horizon."""
        flows = pd.Series(
            self.cash_flows.to_numpy(dtype=float),
            index=self.cash_flows.index.to_numpy(dtype=float),
        )
        if (
            not np.isfinite(flows).all()
            or not np.isfinite(flows.index).all()
            or any(t <= 0 or t > years for t in flows.index)
        ):
            raise ValueError("Cash flows need finite values and dates in (0, horizon]")
        flows = flows.groupby(level=0).sum().sort_index()
        if years not in flows.index:
            flows.loc[years] = 0.0
        return flows

    def human_capital(self, years: float) -> float:
        """Discount net household cash flows over the modeled horizon."""
        flows = self.schedule(years)
        return float(flows @ np.exp(-self.human_capital_discount * flows.index.to_numpy()))


@dataclass(frozen=True)
class Solution:
    """Expose optimal allocations, borrowing, and scenario-level diagnostics."""

    allocation: pd.Series
    loan: float
    loan_ratio: float
    human_capital: float
    wealth: pd.Series
    probabilities: pd.Series
    mean_wealth: float
    target_hit_probability: float
    cvar_shortfall: float
    cash_flow_ledger: pd.DataFrame


def optimize_target(
    payoffs: pd.DataFrame,
    household: Household,
    financing: Financing,
    *,
    years: float,
    target: float,
    weights: pd.Series | None = None,
    confidence: float = 0.95,
    max_loan_ratio: float = 0.0,
    allocation_caps: dict[str, float] | None = None,
    mean_floor: float | None = None,
) -> Solution:
    """Minimize weighted CVaR of positive target shortfall over long-only sleeves.

    Loan ratio is loan / (initial equity + loan). When tied on CVaR, minimize
    borrowing. Terminal wealth includes remaining household cash and repays principal.
    """
    equity = household.equity
    if (
        not np.isfinite([
            equity, years, target, confidence, max_loan_ratio, household.liquidity_reserve,
            household.human_capital_discount, household.human_capital_advance,
        ]).all()
        or min(equity, years) <= 0
        or not 0 < confidence < 1
        or not 0 <= max_loan_ratio < 1
        or min(household.liquidity_reserve, household.human_capital_discount) < 0
        or not 0 <= household.human_capital_advance <= 1
        or (mean_floor is not None and not np.isfinite(mean_floor))
    ):
        raise ValueError("Invalid horizon, household, target, or optimization settings")
    if not payoffs.columns.is_unique or not len(payoffs.columns) or not np.isfinite(payoffs).all().all():
        raise ValueError("Payoffs need unique instrument labels and finite values")

    probs = probabilities(payoffs.index, weights)
    support = probs > 0
    p = probs.loc[support].to_numpy()
    gross = payoffs.loc[support].to_numpy(dtype=float)
    n, m = gross.shape
    flows = household.schedule(years)
    reserve = household.liquidity_reserve
    cumulative_cash = reserve + flows.cumsum()
    capital = household.human_capital(years)
    loan_cap = equity * max_loan_ratio / (1 - max_loan_ratio)
    loan_cap = min(loan_cap, household.human_capital_advance * max(0, capital))
    if (cumulative_cash < 0).any():
        raise ValueError("Household cash flows exhaust the reserve before portfolio proceeds")
    for date, available in cumulative_cash.items():
        interest = financing.interest_factor(date)
        if interest > 0:
            loan_cap = min(loan_cap, available / interest)
    repayment_factor = 1 + financing.interest_factor(years)
    terminal_cash = float(cumulative_cash.iloc[-1])

    # Scale currency variables by starting equity for solver conditioning.
    # Variables: allocations, loan, CVaR threshold, scenario excess losses.
    excess = hstack(
        [csr_matrix(-gross), csr_matrix(np.tile([repayment_factor, -1.0], (n, 1))),
         -eye(n, format="csr")], format="csr"
    )
    b_ub = np.full(n, (terminal_cash - target) / equity)
    extra_rows = []
    extra_rhs = []
    if mean_floor is not None:
        extra_rows.append(np.r_[-p @ gross, repayment_factor, 0.0])
        extra_rhs.append((terminal_cash - mean_floor) / equity)
    for name, cap in (allocation_caps or {}).items():
        if name not in payoffs.columns or not np.isfinite(cap) or not 0 <= cap <= 1:
            raise ValueError("Allocation caps must be fractions for known instruments")
        row = np.zeros(m + 2)
        row[payoffs.columns.get_loc(name)] = 1
        row[m] = -cap
        extra_rows.append(row)
        extra_rhs.append(cap)
    if extra_rows:
        extra = hstack([csr_matrix(extra_rows), csr_matrix((len(extra_rows), n))])
        excess = vstack([excess, extra], format="csr")
        b_ub = np.r_[b_ub, extra_rhs]

    objective = np.r_[np.zeros(m + 2), p / (1 - confidence)]
    objective[m + 1] = 1.0
    budget = csr_matrix(np.r_[np.ones(m), -1.0, np.zeros(n + 1)][None, :])
    bounds = [(0, None)] * m + [(0, loan_cap / equity)] + [(0, None)] * (n + 1)
    optimum = linprog(
        objective, A_ub=excess, b_ub=b_ub, A_eq=budget, b_eq=[1], bounds=bounds, method="highs"
    )
    if not optimum.success:
        raise ValueError(f"Portfolio optimization failed: {optimum.message}")
    loan_objective = np.zeros_like(objective)
    loan_objective[m] = 1
    tied = linprog(
        loan_objective, A_ub=vstack([excess, csr_matrix(objective[None, :])]),
        b_ub=np.r_[b_ub, optimum.fun + 1e-9], A_eq=budget, b_eq=[1],
        bounds=bounds, method="highs"
    )
    result = tied if tied.success else optimum

    loan = float(result.x[m] * equity)
    allocation = pd.Series(result.x[:m] * equity, index=payoffs.columns, name="allocation")
    wealth = (payoffs @ allocation + terminal_cash - repayment_factor * loan).rename("terminal_wealth")
    losses = np.maximum(target - wealth.loc[support].to_numpy(), 0)
    order = np.argsort(losses)[::-1]
    remaining = np.maximum(0, (1 - confidence) - np.r_[0, np.cumsum(p[order][:-1])])
    tail = np.minimum(p[order], remaining)
    ledger = pd.DataFrame({"net_cash_flow": flows, "cash_before_interest": cumulative_cash})
    ledger["cumulative_interest"] = [loan * financing.interest_factor(t) for t in ledger.index]
    ledger["cash_after_interest"] = cumulative_cash - ledger["cumulative_interest"]
    ledger.index.name = "years"
    return Solution(
        allocation, loan, loan / (equity + loan), capital, wealth, probs,
        float(wealth @ probs), float(probs[wealth >= target].sum()),
        float(losses[order] @ tail / (1 - confidence)), ledger,
    )
