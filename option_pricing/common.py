
"""
common.py
=========

Shared utilities used across all option families.

Contents
--------
1. RNG seeding for reproducible Numba Monte Carlo.
2. Estimation of the optimal control-variate coefficient c*.
3. Black-Scholes vanilla European call and put formulas.
4. Confidence interval summaries from repeated MC estimates.
5. Generic timing wrapper.
"""

import math
import time
from typing import Dict

import numpy as np
from numba import njit


@njit(cache=True)
def seed_numba(seed: int) -> None:
    """Seed NumPy's RNG inside Numba-compiled code."""
    np.random.seed(seed)


@njit(cache=True)
def estimate_cstar_numba(x: np.ndarray, y: np.ndarray) -> float:
    """
    Estimate the optimal control-variate coefficient

        c* = -Cov(X,Y) / Var(Y)

    from pilot samples.
    """
    n = x.size
    if n <= 1:
        return 0.0

    xbar = 0.0
    ybar = 0.0
    for i in range(n):
        xbar += x[i]
        ybar += y[i]
    xbar /= n
    ybar /= n

    num = 0.0
    den = 0.0
    for i in range(n):
        dx = x[i] - xbar
        dy = y[i] - ybar
        num += dx * dy
        den += dy * dy

    if den <= 1e-18:
        return 0.0
    return -num / den


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_call_price(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes price of a vanilla European call."""
    if T <= 0.0:
        return max(S0 - K, 0.0)

    if sigma <= 0.0:
        forward_intrinsic = max(S0 * math.exp(r * T) - K, 0.0)
        return math.exp(-r * T) * forward_intrinsic

    d1 = (math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def black_scholes_put_price(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes price of a vanilla European put."""
    if T <= 0.0:
        return max(K - S0, 0.0)

    if sigma <= 0.0:
        forward_intrinsic = max(K - S0 * math.exp(r * T), 0.0)
        return math.exp(-r * T) * forward_intrinsic

    d1 = (math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S0 * norm_cdf(-d1)


def ci95_from_replications(estimates: np.ndarray) -> Dict[str, float]:
    """
    Compute a normal-approximation 95% confidence interval for the mean of
    repeated Monte Carlo price estimates.
    """
    estimates = np.asarray(estimates, dtype=float)
    mean_ = float(np.mean(estimates))
    sd_ = float(np.std(estimates, ddof=1))
    n = len(estimates)
    half_width = 1.96 * sd_ / math.sqrt(n)
    return {
        "mean": mean_,
        "sd": sd_,
        "n": n,
        "half_width": half_width,
        "ci_low": mean_ - half_width,
        "ci_high": mean_ + half_width,
    }


def timed_call(func, *args, **kwargs):
    """Evaluate a callable and return (output, elapsed_seconds)."""
    t0 = time.perf_counter()
    out = func(*args, **kwargs)
    return out, time.perf_counter() - t0
