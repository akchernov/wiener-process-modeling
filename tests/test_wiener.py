import numpy as np
import pytest

from wiener import (
    Experiment,
    brownian_grid,
    continuous_hit_by_one_window,
    covariance,
    empirical_cdf,
    first_exceedance,
    simulate,
    summarize,
    survival_bound,
    window_increments,
    zero_probability,
)


def test_brownian_grid_starts_at_zero_and_has_exact_shape():
    paths = brownian_grid(40, 0.05, np.random.default_rng(18), paths=3)
    assert paths.shape == (3, 41)
    np.testing.assert_array_equal(paths[:, 0], [0.0, 0.0, 0.0])
    assert window_increments(paths, 10).shape == (3, 31)


def test_increment_variance_and_covariance_under_known_gaussian_law():
    n = 40_000
    paths = brownian_grid(8, 0.25, np.random.default_rng(40), paths=n)
    x = window_increments(paths, 4)
    # E[X]=0. For centered Gaussian X,Y with unit variances,
    # Var(XY)=1+Cov(X,Y)^2. Five SE is generous for this fixed seed.
    theory = covariance([0, 0.5, 1], 1.0)
    measured = (x[:, :1] * x[:, [0, 2, 4]]).mean(axis=0)
    assert abs(x[:, 0].mean()) < 5 / np.sqrt(n)
    assert np.all(np.abs(measured - theory) < 5 * np.sqrt((1 + theory**2) / n))


def test_strict_crossing_and_last_node():
    increments = [[3, 1, 2], [2, 2, 3], [2, 2, 2]]
    np.testing.assert_array_equal(first_exceedance(increments, 2), [0, 2, np.inf])


def test_empirical_cdf_retains_censored_paths():
    hits = [0, 3, 5, np.inf, np.inf]
    cdf = empirical_cdf(hits, np.arange(6), 5)
    np.testing.assert_allclose(cdf, [0.2, 0.2, 0.2, 0.4, 0.4, 0.6])
    assert np.all(np.diff(cdf) >= 0)
    with pytest.raises(ValueError, match="horizon"):
        empirical_cdf(hits, [6], 5)
    with pytest.raises(ValueError, match="indices"):
        empirical_cdf([0, -1, np.inf], [1], 5)


def test_coarse_and_fine_grids_share_one_path():
    path = [0, 2, 0, 0, 0, 0, 2]
    x = window_increments(path, 2)
    assert first_exceedance(x, 1) == 4
    assert first_exceedance(x[::2], 1) * 2 == 4
    x_missed = window_increments([0, 0, 0, 2, 0, 0, 0], 2)
    assert first_exceedance(x_missed, 1) == 1
    assert np.isinf(first_exceedance(x_missed[::2], 1))


def test_coupled_simulation_and_zero_mass():
    sim = simulate(Experiment(horizon=2, paths=1800, step=0.01, strides=(1, 5, 20)))
    report = summarize(sim)
    assert report["all_grids_ordered"]
    assert np.all((sim.hits == 0) == (sim.hits[0] == 0))
    exact = zero_probability(1, 1.5)
    estimate = report["grids"][0]["zero_mass"]
    assert abs(estimate - exact) < 5 * np.sqrt(exact * (1 - exact) / 1800)
    assert report["grids"][-1]["restricted_mean"] >= report["grids"][0]["restricted_mean"]


def test_all_censored_still_gives_restricted_mean():
    result = simulate(Experiment(barrier=1e4, horizon=1, paths=10, step=0.05, strides=(1, 5)))
    row = summarize(result)["grids"][0]
    assert row["observed"] == 0
    assert row["hit_by_horizon_wilson_95"][0] == 0
    assert row["conditional_mean"] is None
    assert row["restricted_mean"] == 1.0


def test_grid_validates_alignment_and_nesting():
    with pytest.raises(ValueError, match="align"):
        Experiment(window=1.01, step=0.01, strides=(1, 5, 20))
    with pytest.raises(ValueError, match="nested"):
        Experiment(strides=(1, 4, 5))
    with pytest.raises(ValueError, match="align"):
        Experiment(window=1.001)


def test_geometric_bound_counts_time_zero_as_first_attempt():
    q = 1 - zero_probability(1, 1.5)
    times = [0, np.nextafter(1.0, 0), 1.0, 3.0]
    np.testing.assert_allclose(survival_bound(times, 1, 1.5), [q, q, q**2, q**4])


def test_continuous_one_window_benchmark_is_scale_invariant():
    assert continuous_hit_by_one_window(1, 0) == pytest.approx(0.75 + 1 / (2 * np.pi))
    assert continuous_hit_by_one_window(4, 3) == pytest.approx(continuous_hit_by_one_window(1, 1.5))
    two_independent_endpoints = 1 - (1 - zero_probability(1, 1.5))**2
    assert continuous_hit_by_one_window(1, 1.5) > two_independent_endpoints
