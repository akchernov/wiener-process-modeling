"""Generate first-passage estimates and charts from independent Brownian paths."""

import argparse
from dataclasses import asdict
from itertools import cycle
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from wiener import (
    Experiment, Simulation, continuous_hit_by_one_window, covariance, empirical_cdf,
    simulate, summarize, survival_bound,
)


def save_figure(simulation: Simulation, output: Path) -> None:
    """Plot covariance, the censored ECDF, and a theoretical survival bound."""
    design = simulation.design
    indices = np.arange(design.horizon_steps + 1)
    time = indices * design.step
    lag = simulation.covariance_lags * design.step
    product = simulation.covariance_products
    error = product.std(axis=0, ddof=1) * norm.ppf(0.975) / np.sqrt(design.paths)
    colors = ["#176d5d", "#3472ad", "#a55225"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    cov_ax, cdf_ax, tail_ax = axes
    cov_ax.plot(lag, covariance(lag, design.window), color="#243752", label="Window-overlap theory")
    cov_ax.errorbar(lag, product.mean(axis=0), yerr=error, fmt="o", ms=3,
                    color=colors[0], alpha=0.85, label="Monte Carlo (95% pointwise CI)")
    for hits, stride, color in zip(simulation.hits, design.strides, cycle(colors)):
        cdf = empirical_cdf(hits, indices, design.horizon_steps)
        label = f"h = {stride * design.step:g}"
        cdf_ax.step(time, cdf, where="post", color=color, label=label)
        tail_ax.step(time, 1 - cdf, where="post", color=color, label=label)
    if design.window <= design.horizon:
        cdf_ax.scatter(
            [design.window], [continuous_hit_by_one_window(design.window, design.barrier)],
            marker="D", color="#242133", s=16, zorder=4, label="Continuous, t=L",
        )
    tail_ax.step(time, survival_bound(time, design.window, design.barrier), where="post",
                 ls="--", color="#433462", label="Independent-window bound")
    settings = [
        ("Covariance of increments", "Lag", "Cov(X(0), X(lag))"),
        ("Exceedance by deadline", "Deadline", "Fraction of all paths"),
        ("Waiting beyond deadline", "Deadline", "Fraction of all paths"),
    ]
    for axis, (title, xlabel, ylabel) in zip(axes, settings):
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    cdf_ax.set_ylim(0, 1.03)
    tail_ax.set_ylim(0, 1.03)
    fig.suptitle(f"Sliding Brownian increments | L={design.window:g}, b={design.barrier:g}, "
                 f"T={design.horizon:g}, n={design.paths:,}")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["baseline", "high-barrier"], default="baseline")
    parser.add_argument("--paths", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    if args.paths < 2:
        parser.error("--paths must be at least 2 for Monte Carlo standard errors")
    settings = {"barrier": 2.5, "horizon": 8.0} if args.scenario == "high-barrier" else {}
    design = Experiment(paths=args.paths, seed=args.seed, **settings)
    result = simulate(design)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    summary = {"design": asdict(design), **summarize(result)}
    (output / "estimates.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_figure(result, output / "first-passage.png")
    print(f"{args.scenario}: {design.paths:,} simulated paths. Results in {output}.")


if __name__ == "__main__":
    main()
