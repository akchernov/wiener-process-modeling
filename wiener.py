"""Brownian moving increments and grid-observed first passage."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr
from scipy.stats import norm


def _steps(duration: float, step: float) -> int:
    ratio = duration / step
    steps = round(ratio)
    if not np.isclose(ratio, steps, rtol=0, atol=1e-8):
        raise ValueError("window and horizon must both align with the fine grid")
    return steps


@dataclass(frozen=True)
class Experiment:
    """Fixed-horizon Monte Carlo design with integer nested grid strides."""

    window: float = 1.0
    barrier: float = 1.5
    horizon: float = 40.0
    step: float = 0.0025
    strides: tuple[int, ...] = (1, 5, 20)
    paths: int = 5000
    seed: int = 2026
    batch_size: int = 64

    def __post_init__(self) -> None:
        if not all(np.isfinite(v) and v > 0 for v in (self.window, self.horizon, self.step)):
            raise ValueError("window, horizon and step must be finite and positive")
        if not np.isfinite(self.barrier):
            raise ValueError("barrier must be finite")
        if not all(isinstance(v, Integral) and v > 0 for v in (self.paths, self.batch_size)):
            raise ValueError("paths and batch_size must be positive integers")
        if not self.strides or self.strides[0] != 1:
            raise ValueError("strides must start at 1")
        if not all(isinstance(v, Integral) and v > 0 for v in self.strides):
            raise ValueError("strides must be positive integers")
        if any(coarse <= fine or coarse % fine for fine, coarse in zip(self.strides, self.strides[1:])):
            raise ValueError("strides must specify strictly nested grids from fine to coarse")
        if min(self.window_steps, self.horizon_steps) < 1:
            raise ValueError("window and horizon must span at least one fine step")
        if self.window_steps % self.strides[-1] or self.horizon_steps % self.strides[-1]:
            raise ValueError("window and horizon must align with the coarsest grid")

    @property
    def window_steps(self) -> int:
        return _steps(self.window, self.step)

    @property
    def horizon_steps(self) -> int:
        return _steps(self.horizon, self.step)


def brownian_grid(
    steps: int, step: float, rng: np.random.Generator, paths: int = 1
) -> NDArray[np.float64]:
    """Generate independent paths at grid nodes 0 through steps, inclusive."""
    if not isinstance(steps, Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not isinstance(paths, Integral) or paths < 1 or not np.isfinite(step) or step <= 0:
        raise ValueError("paths and step must be positive")
    grid = np.zeros((paths, steps + 1), dtype=float)
    draws = rng.normal(0.0, np.sqrt(step), size=(paths, steps))
    np.cumsum(draws, axis=-1, out=grid[:, 1:])
    return grid


def window_increments(path: ArrayLike, window_steps: int) -> NDArray[np.float64]:
    """Subtract window endpoints along the last axis, including the last window."""
    values = np.asarray(path, dtype=float)
    if (
        values.ndim < 1
        or not isinstance(window_steps, Integral)
        or not 0 < window_steps < values.shape[-1]
    ):
        raise ValueError("window_steps must be positive and smaller than the path length")
    return values[..., window_steps:] - values[..., :-window_steps]


def first_exceedance(increments: ArrayLike, barrier: float) -> NDArray[np.float64]:
    """Return first strict hit indices along the last axis or +inf for censoring."""
    values = np.asarray(increments, dtype=float)
    if values.ndim < 1 or not values.shape[-1]:
        raise ValueError("increments must contain at least the initial window")
    if not np.isfinite(barrier) or not np.isfinite(values).all():
        raise ValueError("barrier and increments must be finite")
    hits = values > barrier
    return np.where(hits.any(axis=-1), hits.argmax(axis=-1), np.inf)


def covariance(lag: ArrayLike, window: float) -> NDArray[np.float64]:
    """Population covariance from the length of the shared part of two windows."""
    return np.maximum(0, window - np.abs(lag))


def zero_probability(window: float, barrier: float) -> float:
    """Exact probability of a time-zero hit in the continuous and grid models."""
    return float(ndtr(-barrier / np.sqrt(window)))


def continuous_hit_by_one_window(window: float, barrier: float) -> float:
    """Exact P(tau <= L) from the difference of two conditioned Brownian bridges."""
    c = barrier / np.sqrt(window)
    if not np.isfinite(c):
        return float(c < 0)
    q, p, density = ndtr(c), ndtr(-c), norm.pdf(c)
    return float(np.clip(p * (1 + q) + density * (c * q + density), 0, 1))


def survival_bound(time: ArrayLike, window: float, barrier: float) -> NDArray[np.float64]:
    """Upper bound obtained by inspecting independent windows at 0, L, 2L, ..."""
    times = np.asarray(time)
    k = np.floor(times / window)
    return np.exp((k + 1) * norm.logcdf(barrier / np.sqrt(window)))


@dataclass(frozen=True)
class Simulation:
    """Hit indices in fine-grid units, with +inf marking right censoring."""

    design: Experiment
    hits: NDArray[np.float64]
    covariance_lags: NDArray[np.int64]
    covariance_products: NDArray[np.float64]


def simulate(design: Experiment) -> Simulation:
    """Run all grid resolutions on the same paths and sample covariance at t=0."""
    rng = np.random.default_rng(design.seed)
    horizon, window = design.horizon_steps, design.window_steps
    lags = np.unique(np.linspace(0, min(horizon, 2 * window), 21, dtype=int))
    hits = np.empty((len(design.strides), design.paths))
    products = np.empty((design.paths, lags.size))
    for start in range(0, design.paths, design.batch_size):
        stop = min(start + design.batch_size, design.paths)
        w = brownian_grid(horizon + window, design.step, rng, stop - start)
        x = window_increments(w, window)
        products[start:stop] = x[:, :1] * x[:, lags]
        for row, stride in enumerate(design.strides):
            hits[row, start:stop] = first_exceedance(x[:, ::stride], design.barrier) * stride
    return Simulation(design, hits, lags, products)


def empirical_cdf(hits: ArrayLike, deadlines: ArrayLike, horizon_steps: int) -> NDArray[np.float64]:
    """Estimate P(hit by k) on [0, horizon], keeping all paths in the denominator."""
    sample = np.asarray(hits, dtype=float)
    queries = np.asarray(deadlines, dtype=float)
    valid_hits = (
        ((sample >= 0) & (sample <= horizon_steps) & (sample == np.floor(sample)))
        | np.isposinf(sample)
    )
    if sample.ndim != 1 or not sample.size or not valid_hits.all():
        raise ValueError("hits must be event indices within the horizon or +inf")
    if not np.all(np.isfinite(queries) & (queries >= 0) & (queries <= horizon_steps)):
        raise ValueError("deadlines must lie within the observation horizon")
    return np.searchsorted(np.sort(sample), queries, side="right") / sample.size


def wilson(successes: int, count: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for a path-level Bernoulli proportion."""
    z = norm.ppf(0.975)
    p = successes / count
    center = p + z**2 / (2 * count)
    radius = z * np.sqrt((p * (1 - p) + z**2 / (4 * count)) / count)
    denominator = 1 + z**2 / count
    low = 0.0 if successes == 0 else (center - radius) / denominator
    high = 1.0 if successes == count else (center + radius) / denominator
    return float(low), float(high)


def summarize(simulation: Simulation) -> dict:
    """Report identifiable fixed-horizon estimands and paired grid differences."""
    design = simulation.design
    n = design.paths
    deadline = min(design.window_steps, design.horizon_steps)
    fine_by_deadline = simulation.hits[0] <= deadline
    rows = []
    for hits, stride in zip(simulation.hits, design.strides):
        observed = np.isfinite(hits)
        restricted = np.minimum(hits, design.horizon_steps) * design.step
        rmst = float(restricted.mean())
        half = norm.ppf(0.975) * restricted.std(ddof=1) / np.sqrt(n) if n > 1 else None
        zero = int((hits == 0).sum())
        hit_count = int(observed.sum())
        missed_by_deadline = int((fine_by_deadline & (hits > deadline)).sum())
        rows.append({
            "grid_step": stride * design.step,
            "observed": hit_count,
            "censored": n - hit_count,
            "hit_by_horizon": hit_count / n,
            "hit_by_horizon_wilson_95": wilson(hit_count, n),
            "zero_mass": zero / n,
            "zero_mass_wilson_95": wilson(zero, n),
            "hit_by_deadline": float(np.mean(hits <= deadline)),
            "restricted_mean": rmst,
            "restricted_mean_clt_95": (
                (max(0.0, rmst - half), min(design.horizon, rmst + half)) if half is not None else None
            ),
            "conditional_mean": float(hits[observed].mean() * design.step) if hit_count else None,
            "paired_earlier_on_finest": int((simulation.hits[0] < hits).sum()),
            "paired_deadline_hit_gap": missed_by_deadline / n,
            "paired_deadline_hit_gap_wilson_95": wilson(missed_by_deadline, n) if stride > 1 else None,
        })
    return {
        "deadline": deadline * design.step,
        "exact_zero_mass": zero_probability(design.window, design.barrier),
        "exact_continuous_hit_by_window": continuous_hit_by_one_window(design.window, design.barrier),
        "all_grids_ordered": bool(np.all(simulation.hits[:-1] <= simulation.hits[1:])),
        "grids": rows,
    }
