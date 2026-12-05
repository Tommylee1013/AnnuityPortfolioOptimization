"""Apply hard structural interventions and soft scenario views independently."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import softmax


@dataclass(frozen=True)
class Equation:
    """Specify a structural equation with an additive exogenous residual."""

    parents: Mapping[str, float]
    intercept: float = 0.0


@dataclass(frozen=True)
class View:
    """Score a linear combination using a Gaussian likelihood around a target."""

    coefficients: Mapping[str, float]
    target: float
    uncertainty: float


def intervene(
    baseline: pd.DataFrame,
    equations: Mapping[str, Equation],
    actions: Mapping[str, float],
) -> pd.DataFrame:
    """Replace intervened equations and propagate with baseline residuals fixed."""
    if not baseline.columns.is_unique:
        raise ValueError("Scenario columns must be unique")
    unknown = (set(actions) | set(equations) | {
        parent for equation in equations.values() for parent in equation.parents
    }) - set(baseline.columns)
    if unknown:
        raise ValueError(f"Unknown structural variables: {sorted(unknown)}")

    result = baseline.astype(float).copy()
    active = set()
    done = set()

    def evaluate(node: str) -> None:
        if node in done:
            return
        if node in active:
            raise ValueError("Structural equations must form an acyclic graph")
        active.add(node)
        equation = equations.get(node, Equation({}))
        if not np.isfinite([equation.intercept, *equation.parents.values()]).all():
            raise ValueError("Structural coefficients must be finite")
        for parent in equation.parents:
            evaluate(parent)
        if node in actions:
            result[node] = actions[node]
        else:
            for parent, coefficient in equation.parents.items():
                result[node] += coefficient * (result[parent] - baseline[parent])
        active.remove(node)
        done.add(node)

    for node in baseline:
        evaluate(node)
    if not np.isfinite(result).all().all():
        raise ValueError("Structural scenarios and interventions must be finite")
    return result


def probabilities(index: pd.Index, prior: pd.Series | None = None) -> pd.Series:
    """Align and normalize scenario probabilities."""
    if not len(index) or not index.is_unique or (prior is not None and not prior.index.is_unique):
        raise ValueError("Scenario labels must be nonempty and unique")
    if prior is not None and (len(prior) != len(index) or not prior.index.isin(index).all()):
        raise ValueError("Prior weights must cover exactly the supplied scenarios")
    weights = np.ones(len(index)) if prior is None else prior.reindex(index).to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.max() <= 0:
        raise ValueError("Scenario weights must be finite, nonnegative, and have positive mass")
    weights = weights / weights.max()
    return pd.Series(weights / weights.sum(), index=index, name="probability")


def soft_views(
    scenarios: pd.DataFrame, views: list[View], prior: pd.Series | None = None
) -> pd.Series:
    """Reweight unchanged states by independent Gaussian view likelihoods."""
    weights = probabilities(scenarios.index, prior)
    if not views:
        return weights
    log_weights = np.full(len(weights), -np.inf)
    np.log(weights.to_numpy(), out=log_weights, where=weights.to_numpy() > 0)
    for view in views:
        coefficients = pd.Series(view.coefficients, dtype=float)
        if (
            coefficients.empty
            or not np.isfinite([view.target, view.uncertainty, *coefficients]).all()
            or view.uncertainty <= 0
        ):
            raise ValueError("Views need finite inputs, at least one coefficient, and positive uncertainty")
        signal = scenarios.loc[:, coefficients.index] @ coefficients
        if not np.isfinite(signal).all():
            raise ValueError("View signals must be finite")
        log_weights -= 0.5 * ((signal.to_numpy() - view.target) / view.uncertainty) ** 2
    if not np.isfinite(log_weights).any():
        raise ValueError("View likelihood has no numerically usable support")
    return pd.Series(softmax(log_weights), index=scenarios.index, name="probability")
