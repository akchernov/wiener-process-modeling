# Wiener Process Increments & First Passage Time

How much later does a coarse simulation grid detect the first large increment of Brownian motion? This study compares three nested grids on the same simulated paths, estimates first-passage probabilities at fixed deadlines, and measures how a finite observation horizon affects what can be inferred.

Run the [interactive Russian-language dashboard](https://akchernov.github.io/wiener-process-modeling/), read the [research notebook](notebooks/first_passage.ipynb), or inspect the [baseline](reports/baseline/estimates.json) and [high-barrier](reports/high-barrier/estimates.json) results.

## Main results

Each scenario used 5,000 independently simulated paths with a one-unit window and seed 2026. All three grid estimates used the same paths within a scenario.

| Scenario | Grid step | Hit by time 1 | Hit by horizon | Restricted mean | Censored paths |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline, barrier 1.5, horizon 40 | 0.0025 | 31.62% | 100.00% | 3.293 | 0 |
| Baseline, barrier 1.5, horizon 40 | 0.0125 | 29.62% | 100.00% | 3.609 | 0 |
| Baseline, barrier 1.5, horizon 40 | 0.0500 | 26.86% | 100.00% | 4.238 | 0 |
| High barrier 2.5, horizon 8 | 0.0025 | 5.08% | 29.08% | 6.745 | 3,546 |
| High barrier 2.5, horizon 8 | 0.0125 | 4.64% | 26.50% | 6.864 | 3,675 |
| High barrier 2.5, horizon 8 | 0.0500 | 4.04% | 22.28% | 7.056 | 3,886 |

- In the baseline, the finest grid detected 4.76 percentage points more hits by time 1 than the coarsest grid, with a paired 95% Wilson interval of 4.20–5.39 percentage points. The exact continuous-time hit probability for that deadline is 32.72%.
- In the high-barrier run, the finest-grid restricted mean was 6.745 time units. The mean among paths that hit by the horizon was 3.685. The two values answer different questions.
- The baseline time-zero mass was 7.46% versus the exact 6.68%, just below the sample's 95% Wilson interval of 6.76–8.22%. The grids share the starting node, so this discrepancy is Monte Carlo variation and does not depend on grid spacing.

![Covariance, first-passage ECDF, and survival for the high-barrier scenario](reports/high-barrier/first-passage.png)

## Method

For standard Brownian motion $W$ and fixed window $L$, the process $X(t)=W(t+L)-W(t)$ has variance $L$ and covariance $\max(L-|s|,0)$ at lag $s$. The first-passage time is the infimum of the starting times $t\ge0$ at which the window increment strictly exceeds $b$. Disjoint windows are independent, the time-zero event has probability $\Phi(-b/\sqrt{L})$, and inspecting disjoint windows yields a geometric upper bound on the survival probability. An exact continuous-time benchmark at deadline $L$ follows by conditioning on the Gaussian endpoint increments. The [mathematical notes](THEORY.md) give the derivations.

The Python simulation samples normal increments with variance equal to the fine time step. The same path supplies all nested grids. At the common horizon $T$ an event counts as observed if the grid exceeds the barrier at $T$ itself. Each path contributes to the empirical CDF denominator and to the restricted mean $E[\min(\tau_h,T)]$. The report includes pointwise Monte Carlo intervals, which reflect finite-sample variation on the specified grids. Resolving the remaining continuous-time discretization error requires a finer grid or a separate analytic calculation.

## Reproduce

From the repository root, create and activate a Python 3.12 virtual environment with your platform's usual activation command. All runs are CPU-only and use generated paths.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiment --paths 128 --output output/smoke
python -m experiment --output output/baseline
python -m experiment --scenario high-barrier --output output/high-barrier
```

`wiener.py` contains the simulation and statistical estimators. `experiment.py` writes JSON and a PNG without a display. The notebook is optional and can be opened with JupyterLab after `python -m pip install jupyterlab`.

Open `docs/index.html` in a browser or run `python -m http.server 8000 --directory docs` and open the local server on port 8000. The demonstrator has its own seeded browser RNG, so its path realizations differ from the Python report. The same time definitions and censoring rules apply. The `docs/` directory can be used as the GitHub Pages source once hosting is enabled.

## Provenance

Based on an HSE stochastic modeling course report and browser demonstrator credited to Andrei Chernov. The portfolio revision used AI assistance to implement the reproducible Python experiment, add tests, and align the demonstrator's reported estimands with the finite observation horizon. The original course report is retained with the source materials.
