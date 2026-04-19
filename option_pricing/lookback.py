"""
lookback.py
===========

This module implements lookback-call pricing.

Contracts covered
-----------------
- fixed-strike lookback call:
      payoff = (max_t S_t - K)^+
- floating-strike lookback call:
      payoff = (S_T - min_t S_t)^+

As with Asians, lookbacks are path-dependent because the payoff depends on the
running maximum or minimum over the path.

Methods included
----------------
1. Tiny exact path-enumeration CRR reference for pedagogical use.
2. Plain repeated Monte Carlo.
3. AV+CV repeated Monte Carlo.

Control variate used in Monte Carlo
-----------------------------------
    Y = discounted vanilla European call payoff on the same path
with known expectation
    E[Y] = Black-Scholes vanilla call price.
"""

import math

import numpy as np
from numba import njit

from .common import black_scholes_call_price, estimate_cstar_numba


@njit(cache=True)
def _lookback_dfs_numba(step, N, S, prob, minS, maxS, K, u, d, p, floating_code):
    """
    Recursive exact path enumeration for a CRR lookback call.

    State variables
    ---------------
    step  : current depth in the tree
    S     : current stock price
    prob  : probability of the current partial path
    minS  : running minimum along the path so far
    maxS  : running maximum along the path so far

    Because the state includes minS / maxS, the process no longer recombines in
    the usual one-dimensional tree sense.
    """
    if step == N:
        if floating_code == 1:
            payoff = max(S - minS, 0.0)
        else:
            payoff = max(maxS - K, 0.0)
        return prob * payoff

    # Up child.
    Su = S * u

    # Down child.
    Sd = S * d

    # Explore both child paths with updated running extrema.
    return (
        _lookback_dfs_numba(step + 1, N, Su, prob * p, min(minS, Su), max(maxS, Su), K, u, d, p, floating_code)
        +
        _lookback_dfs_numba(step + 1, N, Sd, prob * (1.0 - p), min(minS, Sd), max(maxS, Sd), K, u, d, p, floating_code)
    )


@njit(cache=True)
def mc_lookback_replications_plain_numba(S0, K, T, r, sigma, n_steps, paths_per_rep, n_replications, floating_code):
    """
    Repeated plain Monte Carlo estimator for lookback calls.

    floating_code:
        0 = fixed-strike lookback call
        1 = floating-strike lookback call
    """
    dt = T / n_steps
    nudt = (r - 0.5 * sigma * sigma) * dt
    sigsdt = sigma * math.sqrt(dt)
    disc = math.exp(-r * T)

    estimates = np.empty(n_replications)
    for rep in range(n_replications):
        acc = 0.0
        for _ in range(paths_per_rep):
            S = S0
            minS = S0
            maxS = S0

            # Simulate one path and update running extrema.
            for _step in range(n_steps):
                z = np.random.normal()
                S *= math.exp(nudt + sigsdt * z)
                if S < minS:
                    minS = S
                if S > maxS:
                    maxS = S

            if floating_code == 1:
                x = disc * max(S - minS, 0.0)
            else:
                x = disc * max(maxS - K, 0.0)
            acc += x

        estimates[rep] = acc / paths_per_rep
    return estimates


@njit(cache=True)
def mc_lookback_replications_av_cv_numba(S0, K, T, r, sigma, n_steps, pairs_per_rep, n_replications, pilot_pairs, floating_code, mu_y):
    """
    Repeated AV+CV Monte Carlo estimator for lookback calls.

    Antithetic variates
    -------------------
    Each pair uses one path with Z and one with -Z.

    Control variate
    ---------------
    Y = discounted vanilla call payoff on the same terminal stock level.
    """
    dt = T / n_steps
    nudt = (r - 0.5 * sigma * sigma) * dt
    sigsdt = sigma * math.sqrt(dt)
    disc = math.exp(-r * T)

    estimates = np.empty(n_replications)

    for rep in range(n_replications):
        xp = np.empty(pilot_pairs)
        yp = np.empty(pilot_pairs)

        # Pilot stage for c_hat.
        for j in range(pilot_pairs):
            S1 = S0
            S2 = S0
            minS1 = S0
            minS2 = S0
            maxS1 = S0
            maxS2 = S0

            for _step in range(n_steps):
                z = np.random.normal()
                S1 *= math.exp(nudt + sigsdt * z)
                S2 *= math.exp(nudt - sigsdt * z)
                if S1 < minS1:
                    minS1 = S1
                if S2 < minS2:
                    minS2 = S2
                if S1 > maxS1:
                    maxS1 = S1
                if S2 > maxS2:
                    maxS2 = S2

            if floating_code == 1:
                x1 = disc * max(S1 - minS1, 0.0)
                x2 = disc * max(S2 - minS2, 0.0)
            else:
                x1 = disc * max(maxS1 - K, 0.0)
                x2 = disc * max(maxS2 - K, 0.0)

            y1 = disc * max(S1 - K, 0.0)
            y2 = disc * max(S2 - K, 0.0)

            xp[j] = 0.5 * (x1 + x2)
            yp[j] = 0.5 * (y1 + y2)

        c_hat = estimate_cstar_numba(xp, yp)
        main_pairs = pairs_per_rep - pilot_pairs
        if main_pairs <= 0:
            main_pairs = pairs_per_rep

        # Main stage.
        acc = 0.0
        for _ in range(main_pairs):
            S1 = S0
            S2 = S0
            minS1 = S0
            minS2 = S0
            maxS1 = S0
            maxS2 = S0

            for _step in range(n_steps):
                z = np.random.normal()
                S1 *= math.exp(nudt + sigsdt * z)
                S2 *= math.exp(nudt - sigsdt * z)
                if S1 < minS1:
                    minS1 = S1
                if S2 < minS2:
                    minS2 = S2
                if S1 > maxS1:
                    maxS1 = S1
                if S2 > maxS2:
                    maxS2 = S2

            if floating_code == 1:
                x1 = disc * max(S1 - minS1, 0.0)
                x2 = disc * max(S2 - minS2, 0.0)
            else:
                x1 = disc * max(maxS1 - K, 0.0)
                x2 = disc * max(maxS2 - K, 0.0)

            y1 = disc * max(S1 - K, 0.0)
            y2 = disc * max(S2 - K, 0.0)

            x_pair = 0.5 * (x1 + x2)
            y_pair = 0.5 * (y1 + y2)
            acc += x_pair + c_hat * (y_pair - mu_y)

        estimates[rep] = acc / main_pairs
    return estimates


def crr_lookback_call_exact(S0, K, T, r, sigma, N, strike_type="fixed"):
    """
    Tiny exact path-enumeration CRR lookback price.

    This is exact in the chosen binomial world, but not scalable to large N.
    """
    dt = T / N
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    R = math.exp(r * dt)
    p = (R - d) / (u - d)

    floating_code = 1 if strike_type == "floating" else 0
    expected_payoff = _lookback_dfs_numba(0, N, S0, 1.0, S0, S0, K, u, d, p, floating_code)
    return math.exp(-r * T) * expected_payoff


def mc_lookback_replications_plain(S0, K, T, r, sigma, n_steps, paths_per_rep, n_replications, strike_type="fixed"):
    """
    Python wrapper for plain repeated lookback Monte Carlo.
    """
    floating_code = 1 if strike_type == "floating" else 0
    return mc_lookback_replications_plain_numba(S0, K, T, r, sigma, n_steps, paths_per_rep, n_replications, floating_code)


def mc_lookback_replications_av_cv(S0, K, T, r, sigma, n_steps, paths_per_rep, n_replications, pilot_pairs, strike_type="fixed"):
    """
    Python wrapper for repeated AV+CV lookback Monte Carlo.

    mu_y is the known mean of the vanilla-call control variate.
    """
    mu_y = black_scholes_call_price(S0, K, T, r, sigma)
    floating_code = 1 if strike_type == "floating" else 0
    pairs_per_rep = paths_per_rep // 2

    if pairs_per_rep <= 1:
        raise ValueError("For AV+CV, paths_per_rep must be at least 4.")
    if pilot_pairs >= pairs_per_rep:
        raise ValueError("pilot_pairs must be smaller than paths_per_rep // 2.")

    return mc_lookback_replications_av_cv_numba(S0, K, T, r, sigma, n_steps, pairs_per_rep, n_replications, pilot_pairs, floating_code, mu_y)
