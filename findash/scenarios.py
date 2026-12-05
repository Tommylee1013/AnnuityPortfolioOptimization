"""Generate joint physical-measure market paths on a regular time grid."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Vasicek:
    """Model a decimal annual yield with time measured in years."""

    initial: float
    mean: float
    speed: float
    volatility: float

    def coefficients(self, dt: float) -> tuple[float, float, float]:
        """Return mean-reversion decay, step standard deviation, and shock overlap."""
        if (
            not np.isfinite([self.initial, self.mean, self.speed, self.volatility, dt]).all()
            or min(self.speed, self.volatility) < 0
            or dt <= 0
        ):
            raise ValueError("Vasicek needs finite parameters, nonnegative speed/volatility, and dt > 0")
        x = self.speed * dt
        if x == 0:
            return 1.0, self.volatility * np.sqrt(dt), 1.0
        integral = -np.expm1(-x) / x
        variance = -np.expm1(-2 * x) / (2 * x)
        return np.exp(-x), self.volatility * np.sqrt(dt * variance), integral / np.sqrt(variance)


def annual_log_drift(
    spot: pd.Series, expected_terminal: pd.Series, annual_vol: pd.Series, years: float
) -> pd.Series:
    """Translate an arithmetic expected terminal price into annual log drift."""
    if not spot.index.equals(expected_terminal.index) or not spot.index.equals(annual_vol.index):
        raise ValueError("Price and volatility inputs must share the same ordered labels")
    if (
        not np.isfinite([years]).all()
        or years <= 0
        or not np.isfinite(pd.concat([spot, expected_terminal, annual_vol])).all()
        or (spot <= 0).any()
        or (expected_terminal <= 0).any()
        or (annual_vol < 0).any()
    ):
        raise ValueError("Expected prices and horizon must be positive and volatilities nonnegative")
    return np.log(expected_terminal / spot) / years - 0.5 * annual_vol**2


def simulate(
    spots: pd.Series,
    log_drift: pd.Series,
    annual_vol: pd.Series,
    rate: Vasicek,
    correlation: pd.DataFrame,
    *,
    years: float = 1.0,
    steps: int = 12,
    count: int = 2000,
    seed: int = 42,
    gan=None,
) -> pd.DataFrame:
    """Generate paths indexed by (scenario, step), including time zero.

    Correlation describes instantaneous Brownian shocks. With a fitted GAN,
    its joint log-return sequences replace the equity diffusion. Rates then
    use a linear shock bridge from the GAN's standardized asset innovations.
    """
    if not np.isfinite(years) or years <= 0 or min(steps, count) < 1:
        raise ValueError("Require positive horizon, steps, and scenario count")
    if (
        not len(spots)
        or not spots.index.is_unique
        or "rate" in spots.index
        or not spots.index.equals(log_drift.index)
        or not spots.index.equals(annual_vol.index)
        or not np.isfinite(pd.concat([spots, log_drift, annual_vol])).all()
        or (spots <= 0).any()
        or (annual_vol < 0).any()
    ):
        raise ValueError("Supply aligned finite asset inputs with positive spots and nonnegative volatilities")
    names = spots.index.append(pd.Index(["rate"]))
    matrix = correlation.reindex(index=names, columns=names).to_numpy(dtype=float, copy=True)
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T)
        or not np.allclose(matrix.diagonal(), 1)
        or np.linalg.eigvalsh(matrix).min() < -1e-9
    ):
        raise ValueError("Correlation must be a labeled positive semidefinite correlation matrix")

    dt = years / steps
    decay, rate_std, overlap = rate.coefficients(dt)
    matrix[-1, :-1] *= overlap
    matrix[:-1, -1] *= overlap
    rng = np.random.default_rng(seed)
    if gan is None:
        shocks = rng.multivariate_normal(np.zeros(len(names)), matrix, size=(count, steps))
        increments = log_drift.to_numpy() * dt + shocks[..., :-1] * annual_vol.to_numpy() * np.sqrt(dt)
        rate_shocks = shocks[..., -1]
    else:
        if tuple(spots.index) != gan.columns or not np.isclose(dt, gan.dt_years):
            raise ValueError("GAN asset labels and sampling interval must match the path grid")
        increments = gan.sample(count, steps, seed)
        standardized = (increments - gan.mean) / gan.scale
        # Whiten with the GAN training covariance and impose the requested
        # cross-block coupling in the coordinates of the Gaussian asset model.
        empirical_values, empirical_vectors = np.linalg.eigh(gan.correlation)
        asset_values, asset_vectors = np.linalg.eigh(matrix[:-1, :-1])
        if empirical_values.min() <= 1e-8:
            raise ValueError("GAN training returns must have full-rank correlation")
        whitening = (empirical_vectors / np.sqrt(empirical_values)) @ empirical_vectors.T
        coloring = (asset_vectors * np.sqrt(np.maximum(asset_values, 0))) @ asset_vectors.T
        cross = matrix[:-1, -1]
        beta = np.linalg.pinv(matrix[:-1, :-1]) @ cross
        residual = np.sqrt(max(0, 1 - cross @ beta))
        rate_shocks = standardized @ whitening @ coloring @ beta + rng.normal(size=(count, steps)) * residual

    values = np.empty((count, steps + 1, len(names)))
    values[:, 0, :-1] = spots.to_numpy()
    values[:, 1:, :-1] = spots.to_numpy() * np.exp(np.cumsum(increments, axis=1))
    values[:, 0, -1] = rate.initial
    for step in range(1, steps + 1):
        values[:, step, -1] = rate.mean + decay * (values[:, step - 1, -1] - rate.mean) + rate_std * rate_shocks[:, step - 1]
    index = pd.MultiIndex.from_product([range(count), range(steps + 1)], names=["scenario", "step"])
    return pd.DataFrame(values.reshape(-1, len(names)), index=index, columns=names)


def terminal(paths: pd.DataFrame) -> pd.DataFrame:
    """Select the terminal cross-section from simulation paths."""
    return paths.xs(paths.index.get_level_values("step").max(), level="step")
