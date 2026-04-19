"""
vanilla.py
==========

This module implements vanilla European call and put pricing for the benchmark
framework.

Contracts covered
-----------------
- vanilla European call: payoff = (S_T - K)^+
- vanilla European put : payoff = (K - S_T)^+

Reference lines
---------------
Vanilla options now support *two* deterministic references:
1. Black-Scholes closed-form price.
2. CRR lattice price.

Why keep both
-------------
For vanilla options, Black-Scholes is the exact closed-form benchmark under the
continuous-time GBM model, while CRR is the discrete-time lattice analogue that
should converge to Black-Scholes as N grows. Showing both references is useful
because it lets the user see at the same time:
- whether Monte Carlo is consistent with the continuous-time benchmark, and
- whether the chosen CRR lattice resolution is already close enough.

Monte Carlo design
------------------
Because the vanilla payoff depends only on S_T, we simulate the terminal stock
directly rather than carrying a full path.

Plain MC:
    X = e^{-rT} payoff(S_T)

AV+CV MC:
    - Antithetic variates via Z and -Z.
    - Control variate Y = e^{-rT} S_T with known mean E[Y] = S0.
"""

import math

import numpy as np
from numba import njit

from .common import (
    black_scholes_call_price,
    black_scholes_put_price,
    estimate_cstar_numba,
)


# ============================================================
# 1) Deterministic references: CRR lattice
# ============================================================

@njit(cache=True)
def crr_vanilla_option_numba(S0, K, T, r, sigma, N, is_call):
    """
    Standard CRR lattice price for a European vanilla call or put.

    Parameters
    ----------
    is_call:
        1 -> call
        0 -> put
    """
    dt = T / N
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    R = math.exp(r * dt)
    p = (R - d) / (u - d)
    disc = math.exp(-r * dt)

    values = np.empty(N + 1)
    for j in range(N + 1):
        ST = S0 * (u ** j) * (d ** (N - j))
        if is_call == 1:
            values[j] = max(ST - K, 0.0)
        else:
            values[j] = max(K - ST, 0.0)

    for i in range(N - 1, -1, -1):
        new_values = np.empty(i + 1)
        for j in range(i + 1):
            new_values[j] = disc * (p * values[j + 1] + (1.0 - p) * values[j])
        values = new_values

    return values[0]


def crr_vanilla_option_price(S0: float, K: float, T: float, r: float, sigma: float, N: int, option_type: str):
    """User-facing CRR lattice price for a vanilla European call or put."""
    if option_type not in {"call", "put"}:
        raise ValueError(f"Unknown option_type: {option_type}")
    return crr_vanilla_option_numba(S0, K, T, r, sigma, N, 1 if option_type == "call" else 0)


# ============================================================
# 2) Plain repeated MC
# ============================================================

@njit(cache=True)
def mc_vanilla_replications_plain_numba(
    S0, K, T, r, sigma,
    paths_per_rep, n_replications, is_call,
):
    """
    Repeated plain Monte Carlo estimates for a vanilla European option.

    The terminal stock is sampled directly:
        S_T = S0 * exp((r - 0.5 sigma^2)T + sigma sqrt(T) Z).
    """
    muT = (r - 0.5 * sigma * sigma) * T
    sigT = sigma * math.sqrt(T)
    disc = math.exp(-r * T)

    estimates = np.empty(n_replications)

    for rep in range(n_replications):
        acc = 0.0
        for _ in range(paths_per_rep):
            z = np.random.normal()
            ST = S0 * math.exp(muT + sigT * z)

            if is_call == 1:
                x = disc * max(ST - K, 0.0)
            else:
                x = disc * max(K - ST, 0.0)

            acc += x

        estimates[rep] = acc / paths_per_rep

    return estimates


# ============================================================
# 3) AV + CV repeated MC
# ============================================================

@njit(cache=True)
def mc_vanilla_replications_av_cv_numba(
    S0, K, T, r, sigma,
    pairs_per_rep, n_replications, pilot_pairs, is_call, mu_y,
):
    """
    Repeated AV+CV Monte Carlo estimates for a vanilla European option.

    Antithetic variates
    -------------------
    Use one draw Z and its mirror -Z.

    Control variate
    ---------------
    Y = e^{-rT} S_T
    with known mean
        E[Y] = S0.
    """
    muT = (r - 0.5 * sigma * sigma) * T
    sigT = sigma * math.sqrt(T)
    disc = math.exp(-r * T)

    estimates = np.empty(n_replications)

    for rep in range(n_replications):
        xp = np.empty(pilot_pairs)
        yp = np.empty(pilot_pairs)

        # Pilot stage for c_hat.
        for j in range(pilot_pairs):
            z = np.random.normal()

            ST1 = S0 * math.exp(muT + sigT * z)
            ST2 = S0 * math.exp(muT - sigT * z)

            if is_call == 1:
                x1 = disc * max(ST1 - K, 0.0)
                x2 = disc * max(ST2 - K, 0.0)
            else:
                x1 = disc * max(K - ST1, 0.0)
                x2 = disc * max(K - ST2, 0.0)

            y1 = disc * ST1
            y2 = disc * ST2

            xp[j] = 0.5 * (x1 + x2)
            yp[j] = 0.5 * (y1 + y2)

        c_hat = estimate_cstar_numba(xp, yp)

        main_pairs = pairs_per_rep - pilot_pairs
        if main_pairs <= 0:
            main_pairs = pairs_per_rep

        acc = 0.0
        for _ in range(main_pairs):
            z = np.random.normal()

            ST1 = S0 * math.exp(muT + sigT * z)
            ST2 = S0 * math.exp(muT - sigT * z)

            if is_call == 1:
                x1 = disc * max(ST1 - K, 0.0)
                x2 = disc * max(ST2 - K, 0.0)
            else:
                x1 = disc * max(K - ST1, 0.0)
                x2 = disc * max(K - ST2, 0.0)

            y1 = disc * ST1
            y2 = disc * ST2

            x_pair = 0.5 * (x1 + x2)
            y_pair = 0.5 * (y1 + y2)

            acc += x_pair + c_hat * (y_pair - mu_y)

        estimates[rep] = acc / main_pairs

    return estimates


# ============================================================
# 4) Reference metadata wrappers
# ============================================================

def vanilla_reference_prices(S0: float, K: float, T: float, r: float, sigma: float, N_crr: int, option_type: str):
    """
    Return both deterministic vanilla references.

    Output
    ------
    dict with keys:
        bs_value, bs_label, bs_detail,
        crr_value, crr_label, crr_detail
    """
    if option_type == "call":
        bs_value = black_scholes_call_price(S0, K, T, r, sigma)
    elif option_type == "put":
        bs_value = black_scholes_put_price(S0, K, T, r, sigma)
    else:
        raise ValueError(f"Unknown option_type: {option_type}")

    crr_value = crr_vanilla_option_price(S0, K, T, r, sigma, N_crr, option_type)

    return {
        "bs_value": bs_value,
        "bs_label": "Closed-form reference",
        "bs_detail": "Black-Scholes closed form",
        "crr_value": crr_value,
        "crr_label": "Lattice",
        "crr_detail": f"CRR N={N_crr}",
    }


# Backward-compatible helper if older code still imports singular naming.
def vanilla_reference_price(S0: float, K: float, T: float, r: float, sigma: float, option_type: str):
    """Return only the Black-Scholes vanilla reference for backward compatibility."""
    refs = vanilla_reference_prices(S0, K, T, r, sigma, N_crr=400, option_type=option_type)
    return refs["bs_value"], refs["bs_label"], refs["bs_detail"]


def mc_vanilla_replications_plain(
    S0, K, T, r, sigma,
    paths_per_rep, n_replications, option_type="call",
):
    """User-facing wrapper for plain repeated vanilla MC."""
    is_call = 1 if option_type == "call" else 0
    return mc_vanilla_replications_plain_numba(
        S0, K, T, r, sigma,
        paths_per_rep, n_replications, is_call,
    )


def mc_vanilla_replications_av_cv(
    S0, K, T, r, sigma,
    paths_per_rep, n_replications, pilot_pairs, option_type="call",
):
    """User-facing wrapper for repeated AV+CV vanilla MC."""
    is_call = 1 if option_type == "call" else 0
    mu_y = S0  # E[e^{-rT} S_T] under Q

    pairs_per_rep = paths_per_rep // 2
    if pairs_per_rep <= 1:
        raise ValueError("For AV+CV, paths_per_rep must be at least 4.")
    if pilot_pairs >= pairs_per_rep:
        raise ValueError("pilot_pairs must be smaller than paths_per_rep // 2.")

    return mc_vanilla_replications_av_cv_numba(
        S0, K, T, r, sigma,
        pairs_per_rep, n_replications, pilot_pairs, is_call, mu_y,
    )
