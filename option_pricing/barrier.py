"""
barrier.py
==========

This module implements barrier-call pricing.

Barrier family covered
----------------------
- up-and-out call
- up-and-in call
- down-and-out call
- down-and-in call

Two numerical families are provided:
1. CRR lattice pricing for the deterministic reference line.
2. Repeated Monte Carlo pricing, both plain and AV+CV.

Core mathematical identities
----------------------------
CRR step parameters:
    dt = T / N
    u  = exp(sigma * sqrt(dt))
    d  = 1/u
    p  = (exp(r dt) - d) / (u - d)

Discounting per step:
    disc = exp(-r dt)

Barrier parity:
    Vanilla Call = Knock-In Call + Knock-Out Call

Control variate used in Monte Carlo:
    Y = discounted vanilla European call payoff on the same path
with known mean
    E[Y] = Black-Scholes vanilla call price.
"""

import math

import numpy as np
from numba import njit

# Shared utilities:
# - black_scholes_call_price for the control-variate mean
# - estimate_cstar_numba for pilot estimation of c*
from .common import black_scholes_call_price, estimate_cstar_numba


@njit(cache=True)
def crr_vanilla_call_numba(S0, K, T, r, sigma, N):
    """
    Standard CRR lattice price for a European vanilla call.

    This function is used directly for barrier in/out parity.
    """
    # Time step length.
    dt = T / N

    # Up and down multipliers in the CRR model.
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u

    # Gross risk-free growth over one step.
    R = math.exp(r * dt)

    # Risk-neutral probability chosen so that discounted stock is a martingale.
    p = (R - d) / (u - d)

    # One-step discount factor.
    disc = math.exp(-r * dt)

    # Terminal node values V_N(j), j=0,...,N.
    values = np.empty(N + 1)

    # Compute terminal payoffs max(S_T - K, 0).
    for j in range(N + 1):
        S = S0 * (u ** j) * (d ** (N - j))
        values[j] = max(S - K, 0.0)

    # Backward induction:
    #   V_i(j) = disc * [ p V_{i+1}(j+1) + (1-p) V_{i+1}(j) ]
    for i in range(N - 1, -1, -1):
        new_values = np.empty(i + 1)
        for j in range(i + 1):
            new_values[j] = disc * (p * values[j + 1] + (1.0 - p) * values[j])
        values = new_values

    # Root value V_0(0).
    return values[0]


@njit(cache=True)
def crr_barrier_out_call_numba(S0, K, B, T, r, sigma, N, is_up):
    """
    CRR price of a knock-out barrier call with discrete monitoring at tree dates.

    is_up = True  -> up-and-out
    is_up = False -> down-and-out

    Logic
    -----
    If the barrier condition has already been violated at a node, the option
    value at that node is immediately set to zero.
    """
    dt = T / N
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    R = math.exp(r * dt)
    p = (R - d) / (u - d)
    disc = math.exp(-r * dt)

    values = np.empty(N + 1)

    # Terminal payoffs with knockout logic.
    for j in range(N + 1):
        S = S0 * (u ** j) * (d ** (N - j))
        knocked = S >= B if is_up else S <= B
        values[j] = 0.0 if knocked else max(S - K, 0.0)

    # Backward induction with knockout condition checked at each node.
    for i in range(N - 1, -1, -1):
        new_values = np.empty(i + 1)
        for j in range(i + 1):
            S = S0 * (u ** j) * (d ** (i - j))
            knocked = S >= B if is_up else S <= B
            if knocked:
                new_values[j] = 0.0
            else:
                new_values[j] = disc * (p * values[j + 1] + (1.0 - p) * values[j])
        values = new_values

    return values[0]


@njit(cache=True)
def mc_barrier_replications_plain_numba(
    S0, K, B, T, r, sigma,
    n_steps, paths_per_rep, n_replications,
    is_up, knock_in,
):
    """
    Repeated plain Monte Carlo estimates for a barrier call.

    One replication = average of `paths_per_rep` discounted path payoffs.
    The function returns the array of replication-level estimates.

    Risk-neutral path dynamics:
        S_{t+dt} = S_t * exp((r - 0.5 sigma^2) dt + sigma sqrt(dt) Z)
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
            hit = False
            for _step in range(n_steps):
                z = np.random.normal()
                S *= math.exp(nudt + sigsdt * z)
                if is_up:
                    if S >= B:
                        hit = True
                else:
                    if S <= B:
                        hit = True

            # Discounted vanilla call payoff at terminal stock S_T.
            vanilla_disc_payoff = disc * max(S - K, 0.0)

            # Convert vanilla payoff into barrier payoff.
            if knock_in == 1:
                acc += vanilla_disc_payoff if hit else 0.0
            else:
                acc += 0.0 if hit else vanilla_disc_payoff

        estimates[rep] = acc / paths_per_rep

    return estimates


@njit(cache=True)
def mc_barrier_replications_av_cv_numba(
    S0, K, B, T, r, sigma,
    n_steps, pairs_per_rep, n_replications,
    pilot_pairs, is_up, knock_in, mu_y,
):
    """
    Repeated Monte Carlo estimates for a barrier call using:
    - antithetic variates (AV), and
    - control variates (CV).

    Construction
    ------------
    For each antithetic pair, we simulate one path with Z and one with -Z.
    The pair average is used as the basic AV estimator.

    Target X:
        discounted barrier payoff pair-average

    Control Y:
        discounted vanilla call payoff pair-average

    Adjusted estimator:
        X_cv = X + c_hat (Y - mu_y)
    where mu_y is the Black-Scholes call price.
    """
    dt = T / n_steps
    nudt = (r - 0.5 * sigma * sigma) * dt
    sigsdt = sigma * math.sqrt(dt)
    disc = math.exp(-r * T)

    estimates = np.empty(n_replications)

    for rep in range(n_replications):
        # Pilot arrays for estimating c_hat.
        xp = np.empty(pilot_pairs)
        yp = np.empty(pilot_pairs)

        # --------------------------
        # Pilot stage
        # --------------------------
        for j in range(pilot_pairs):
            S1 = S0
            S2 = S0
            hit1 = False
            hit2 = False

            for _step in range(n_steps):
                z = np.random.normal()

                # Antithetic multipliers:
                # path 1 uses +z, path 2 uses -z.
                m1 = math.exp(nudt + sigsdt * z)
                m2 = math.exp(nudt - sigsdt * z)
                S1 *= m1
                S2 *= m2

                # Barrier-hit tracking.
                if is_up:
                    if S1 >= B:
                        hit1 = True
                    if S2 >= B:
                        hit2 = True
                else:
                    if S1 <= B:
                        hit1 = True
                    if S2 <= B:
                        hit2 = True

            # Control variate = discounted vanilla payoff.
            y1 = disc * max(S1 - K, 0.0)
            y2 = disc * max(S2 - K, 0.0)

            # Target = discounted barrier payoff.
            x1 = 0.0
            x2 = 0.0
            if knock_in == 1:
                if hit1:
                    x1 = y1
                if hit2:
                    x2 = y2
            else:
                if not hit1:
                    x1 = y1
                if not hit2:
                    x2 = y2

            # Pair-average target and control.
            xp[j] = 0.5 * (x1 + x2)
            yp[j] = 0.5 * (y1 + y2)

        # Estimate c* from the pilot sample.
        c_hat = estimate_cstar_numba(xp, yp)

        # Remaining pairs are used for the final adjusted estimator.
        main_pairs = pairs_per_rep - pilot_pairs
        if main_pairs <= 0:
            main_pairs = pairs_per_rep

        acc = 0.0
        for _ in range(main_pairs):
            S1 = S0
            S2 = S0
            hit1 = False
            hit2 = False

            for _step in range(n_steps):
                z = np.random.normal()
                m1 = math.exp(nudt + sigsdt * z)
                m2 = math.exp(nudt - sigsdt * z)
                S1 *= m1
                S2 *= m2

                if is_up:
                    if S1 >= B:
                        hit1 = True
                    if S2 >= B:
                        hit2 = True
                else:
                    if S1 <= B:
                        hit1 = True
                    if S2 <= B:
                        hit2 = True

            y1 = disc * max(S1 - K, 0.0)
            y2 = disc * max(S2 - K, 0.0)

            x1 = 0.0
            x2 = 0.0
            if knock_in == 1:
                if hit1:
                    x1 = y1
                if hit2:
                    x2 = y2
            else:
                if not hit1:
                    x1 = y1
                if not hit2:
                    x2 = y2

            x_pair = 0.5 * (x1 + x2)
            y_pair = 0.5 * (y1 + y2)

            # Control-variate adjustment.
            acc += x_pair + c_hat * (y_pair - mu_y)

        estimates[rep] = acc / main_pairs

    return estimates


def crr_barrier_call(S0, K, B, T, r, sigma, N, variant):
    """
    User-facing barrier wrapper for all 4 call variants.

    For knock-in variants, we use parity:
        Knock-In = Vanilla - Knock-Out.
    """
    vanilla = crr_vanilla_call_numba(S0, K, T, r, sigma, N)

    if variant == "up-and-out":
        return crr_barrier_out_call_numba(S0, K, B, T, r, sigma, N, True)
    if variant == "down-and-out":
        return crr_barrier_out_call_numba(S0, K, B, T, r, sigma, N, False)
    if variant == "up-and-in":
        return vanilla - crr_barrier_out_call_numba(S0, K, B, T, r, sigma, N, True)
    if variant == "down-and-in":
        return vanilla - crr_barrier_out_call_numba(S0, K, B, T, r, sigma, N, False)
    raise ValueError(f"Unknown barrier variant: {variant}")


def mc_barrier_replications_plain(S0, K, B, T, r, sigma, n_steps, paths_per_rep, n_replications, variant):
    """
    Python convenience wrapper that maps a text variant name to the integer/
    boolean flags required by the Numba kernel.
    """
    if variant == "up-and-out":
        return mc_barrier_replications_plain_numba(S0, K, B, T, r, sigma, n_steps, paths_per_rep, n_replications, True, 0)
    if variant == "up-and-in":
        return mc_barrier_replications_plain_numba(S0, K, B, T, r, sigma, n_steps, paths_per_rep, n_replications, True, 1)
    if variant == "down-and-out":
        return mc_barrier_replications_plain_numba(S0, K, B, T, r, sigma, n_steps, paths_per_rep, n_replications, False, 0)
    if variant == "down-and-in":
        return mc_barrier_replications_plain_numba(S0, K, B, T, r, sigma, n_steps, paths_per_rep, n_replications, False, 1)
    raise ValueError(f"Unknown barrier variant: {variant}")


def mc_barrier_replications_av_cv(S0, K, B, T, r, sigma, n_steps, paths_per_rep, n_replications, pilot_pairs, variant):
    """
    Python wrapper for AV+CV repeated barrier MC.

    The mean of the control variate is the Black-Scholes vanilla call price.
    """
    mu_y = black_scholes_call_price(S0, K, T, r, sigma)
    pairs_per_rep = paths_per_rep // 2

    if pairs_per_rep <= 1:
        raise ValueError("For AV+CV, paths_per_rep must be at least 4.")
    if pilot_pairs >= pairs_per_rep:
        raise ValueError("pilot_pairs must be smaller than paths_per_rep // 2.")

    if variant == "up-and-out":
        return mc_barrier_replications_av_cv_numba(S0, K, B, T, r, sigma, n_steps, pairs_per_rep, n_replications, pilot_pairs, True, 0, mu_y)
    if variant == "up-and-in":
        return mc_barrier_replications_av_cv_numba(S0, K, B, T, r, sigma, n_steps, pairs_per_rep, n_replications, pilot_pairs, True, 1, mu_y)
    if variant == "down-and-out":
        return mc_barrier_replications_av_cv_numba(S0, K, B, T, r, sigma, n_steps, pairs_per_rep, n_replications, pilot_pairs, False, 0, mu_y)
    if variant == "down-and-in":
        return mc_barrier_replications_av_cv_numba(S0, K, B, T, r, sigma, n_steps, pairs_per_rep, n_replications, pilot_pairs, False, 1, mu_y)
    raise ValueError(f"Unknown barrier variant: {variant}")
