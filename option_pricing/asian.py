import math
from typing import Optional, Tuple

import numpy as np
from numba import njit

from .common import estimate_cstar_numba, seed_numba


# ============================================================
# 1) Legacy exact path-enumeration CRR Asian pricer
#    Keep it for tiny-N pedagogical checks only.
#    It is NOT the recommended production benchmark.
# ============================================================

@njit(cache=True)
def _asian_dfs_numba(
    step,
    N,
    S,
    prob,
    sumS,
    sumLogS,
    K,
    u,
    d,
    p,
    avg_type_code,
    strike_type_code,
    include_S0_in_average,
):
    if step == N:
        m = N + 1 if include_S0_in_average == 1 else N
        if avg_type_code == 0:
            A = sumS / m
        else:
            A = math.exp(sumLogS / m)

        if strike_type_code == 0:
            payoff = max(A - K, 0.0)
        else:
            payoff = max(S - A, 0.0)
        return prob * payoff

    Su = S * u
    Sd = S * d

    return (
        _asian_dfs_numba(
            step + 1,
            N,
            Su,
            prob * p,
            sumS + Su,
            sumLogS + math.log(Su),
            K,
            u,
            d,
            p,
            avg_type_code,
            strike_type_code,
            include_S0_in_average,
        )
        + _asian_dfs_numba(
            step + 1,
            N,
            Sd,
            prob * (1.0 - p),
            sumS + Sd,
            sumLogS + math.log(Sd),
            K,
            u,
            d,
            p,
            avg_type_code,
            strike_type_code,
            include_S0_in_average,
        )
    )


def crr_asian_call_exact_toy(
    S0,
    K,
    T,
    r,
    sigma,
    N,
    avg_type="arithmetic",
    strike_type="fixed",
    include_S0_in_average=False,
):
    """
    Exact CRR path-enumeration Asian call.

    This is only suitable for very small N. It is kept as a toy / pedagogical
    diagnostic, not as the main benchmark for 252-fixing Asians.
    """
    dt = T / N
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    R = math.exp(r * dt)
    p = (R - d) / (u - d)

    avg_type_code = 0 if avg_type == "arithmetic" else 1
    strike_type_code = 0 if strike_type == "fixed" else 1
    include_S0_code = 1 if include_S0_in_average else 0

    if include_S0_in_average:
        sumS0 = S0
        sumLogS0 = math.log(S0)
    else:
        sumS0 = 0.0
        sumLogS0 = 0.0

    expected_payoff = _asian_dfs_numba(
        0,
        N,
        S0,
        1.0,
        sumS0,
        sumLogS0,
        K,
        u,
        d,
        p,
        avg_type_code,
        strike_type_code,
        include_S0_code,
    )
    return math.exp(-r * T) * expected_payoff


# ============================================================
# 2) Closed-form geometric Asian references (discrete monitoring,
#    excluding S0 from the average by convention)
# ============================================================

def _geom_asian_log_moments(S0: float, T: float, r: float, sigma: float, n_steps: int) -> Tuple[float, float]:
    """
    Return (m, v) for ln(G), where
        G = (prod_{i=1}^n S(t_i))^(1/n),  t_i = iT/n,
    under risk-neutral GBM and discrete monitoring excluding S0.

    ln(G) ~ N(m, v).
    """
    n = n_steps
    mu = (r - 0.5 * sigma * sigma)
    m = math.log(S0) + ((n + 1) / (2.0 * n)) * mu * T
    v = sigma * sigma * T * ((n + 1) * (2 * n + 1) / (6.0 * n * n))
    return m, v


def expected_discounted_arithmetic_average(S0: float, T: float, r: float, n_steps: int) -> float:
    dt = T / n_steps
    total = 0.0
    for i in range(1, n_steps + 1):
        total += S0 * math.exp(r * i * dt)
    mean_avg = total / n_steps
    return math.exp(-r * T) * mean_avg


def expected_discounted_geometric_average(S0: float, T: float, r: float, sigma: float, n_steps: int) -> float:
    m, v = _geom_asian_log_moments(S0, T, r, sigma, n_steps)
    return math.exp(-r * T) * math.exp(m + 0.5 * v)


def geometric_asian_call_closed_form_discrete(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_steps: int,
    strike_type: str = "fixed",
) -> float:
    """
    Closed-form price of a discrete geometric-average Asian call.

    Supported strike_type:
        - "fixed"    payoff = max(G - K, 0)
        - "floating" payoff = max(S_T - G, 0)

    Monitoring dates are t_i = iT/n, i=1,...,n, excluding S0.
    """
    m_g, v_g = _geom_asian_log_moments(S0, T, r, sigma, n_steps)
    s_g = math.sqrt(v_g)

    if strike_type == "fixed":
        if s_g <= 0.0:
            g_det = math.exp(m_g)
            return math.exp(-r * T) * max(g_det - K, 0.0)

        d1 = (m_g - math.log(K) + v_g) / s_g
        d2 = (m_g - math.log(K)) / s_g
        return math.exp(-r * T) * (
            math.exp(m_g + 0.5 * v_g) * 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
            - K * 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
        )

    if strike_type == "floating":
        # Joint-lognormal closed form for E[e^{-rT}(S_T - G)^+].
        # Let A = ln(S_T), B = ln(G), D = A - B.
        # Then A, B, D are jointly normal.
        m_a = math.log(S0) + (r - 0.5 * sigma * sigma) * T
        v_a = sigma * sigma * T

        n = n_steps
        cov_ab = sigma * sigma * T * ((n + 1) / (2.0 * n))
        m_d = m_a - m_g
        v_d = v_a + v_g - 2.0 * cov_ab
        if v_d <= 0.0:
            return 0.0
        s_d = math.sqrt(v_d)

        cov_a_d = v_a - cov_ab
        cov_b_d = cov_ab - v_g

        z1 = (m_d + cov_a_d) / s_d
        z2 = (m_d + cov_b_d) / s_d

        Nd1 = 0.5 * (1.0 + math.erf(z1 / math.sqrt(2.0)))
        Nd2 = 0.5 * (1.0 + math.erf(z2 / math.sqrt(2.0)))

        term1 = S0 * Nd1
        term2 = math.exp(-r * T) * math.exp(m_g + 0.5 * v_g) * Nd2
        return term1 - term2

    raise ValueError(f"Unknown strike_type: {strike_type}")


# ============================================================
# 3) Plain MC replications for Asian options
# ============================================================

@njit(cache=True)
def mc_asian_replications_plain_numba(
    S0,
    K,
    T,
    r,
    sigma,
    n_steps,
    paths_per_rep,
    n_replications,
    avg_type_code,
    strike_type_code,
):
    dt = T / n_steps
    nudt = (r - 0.5 * sigma * sigma) * dt
    sigsdt = sigma * math.sqrt(dt)
    disc = math.exp(-r * T)

    estimates = np.empty(n_replications)
    for rep in range(n_replications):
        acc = 0.0
        for _ in range(paths_per_rep):
            S = S0
            sumS = 0.0
            sumLogS = 0.0
            for _step in range(n_steps):
                z = np.random.normal()
                S *= math.exp(nudt + sigsdt * z)
                sumS += S
                sumLogS += math.log(S)

            if avg_type_code == 0:
                A = sumS / n_steps
            else:
                A = math.exp(sumLogS / n_steps)

            if strike_type_code == 0:
                x = disc * max(A - K, 0.0)
            else:
                x = disc * max(S - A, 0.0)
            acc += x

        estimates[rep] = acc / paths_per_rep
    return estimates


# ============================================================
# 4) AV + CV replications for Asian options
#
# Strategy:
#   - Arithmetic Asians: use the MATCHING geometric Asian payoff as control.
#       fixed     X = e^{-rT}(A_arith - K)^+
#                 Y = e^{-rT}(G - K)^+
#       floating  X = e^{-rT}(S_T - A_arith)^+
#                 Y = e^{-rT}(S_T - G)^+
#
#     mu_Y is available in closed form via geometric_asian_call_closed_form_discrete.
#
#   - Geometric Asians: use level/spread controls with known means.
#       fixed     Y = e^{-rT} G
#       floating  Y = e^{-rT}(S_T - G)
# ============================================================

@njit(cache=True)
def mc_asian_replications_av_cv_numba(
    S0,
    K,
    T,
    r,
    sigma,
    n_steps,
    pairs_per_rep,
    n_replications,
    pilot_pairs,
    avg_type_code,
    strike_type_code,
    mu_y,
):
    dt = T / n_steps
    nudt = (r - 0.5 * sigma * sigma) * dt
    sigsdt = sigma * math.sqrt(dt)
    disc = math.exp(-r * T)

    estimates = np.empty(n_replications)

    for rep in range(n_replications):
        xp = np.empty(pilot_pairs)
        yp = np.empty(pilot_pairs)

        # --------------------------
        # Pilot stage for c_hat
        # --------------------------
        for j in range(pilot_pairs):
            S1 = S0
            S2 = S0
            sumS1 = 0.0
            sumS2 = 0.0
            sumLogS1 = 0.0
            sumLogS2 = 0.0

            for _step in range(n_steps):
                z = np.random.normal()
                S1 *= math.exp(nudt + sigsdt * z)
                S2 *= math.exp(nudt - sigsdt * z)
                sumS1 += S1
                sumS2 += S2
                sumLogS1 += math.log(S1)
                sumLogS2 += math.log(S2)

            A1 = sumS1 / n_steps
            A2 = sumS2 / n_steps
            G1 = math.exp(sumLogS1 / n_steps)
            G2 = math.exp(sumLogS2 / n_steps)

            # Target X
            if avg_type_code == 0:
                if strike_type_code == 0:
                    x1 = disc * max(A1 - K, 0.0)
                    x2 = disc * max(A2 - K, 0.0)
                    y1 = disc * max(G1 - K, 0.0)
                    y2 = disc * max(G2 - K, 0.0)
                else:
                    x1 = disc * max(S1 - A1, 0.0)
                    x2 = disc * max(S2 - A2, 0.0)
                    y1 = disc * max(S1 - G1, 0.0)
                    y2 = disc * max(S2 - G2, 0.0)
            else:
                if strike_type_code == 0:
                    x1 = disc * max(G1 - K, 0.0)
                    x2 = disc * max(G2 - K, 0.0)
                    y1 = disc * G1
                    y2 = disc * G2
                else:
                    x1 = disc * max(S1 - G1, 0.0)
                    x2 = disc * max(S2 - G2, 0.0)
                    y1 = disc * (S1 - G1)
                    y2 = disc * (S2 - G2)

            xp[j] = 0.5 * (x1 + x2)
            yp[j] = 0.5 * (y1 + y2)

        c_hat = estimate_cstar_numba(xp, yp)
        main_pairs = pairs_per_rep - pilot_pairs
        if main_pairs <= 0:
            main_pairs = pairs_per_rep

        # --------------------------
        # Main stage
        # --------------------------
        acc = 0.0
        for _ in range(main_pairs):
            S1 = S0
            S2 = S0
            sumS1 = 0.0
            sumS2 = 0.0
            sumLogS1 = 0.0
            sumLogS2 = 0.0

            for _step in range(n_steps):
                z = np.random.normal()
                S1 *= math.exp(nudt + sigsdt * z)
                S2 *= math.exp(nudt - sigsdt * z)
                sumS1 += S1
                sumS2 += S2
                sumLogS1 += math.log(S1)
                sumLogS2 += math.log(S2)

            A1 = sumS1 / n_steps
            A2 = sumS2 / n_steps
            G1 = math.exp(sumLogS1 / n_steps)
            G2 = math.exp(sumLogS2 / n_steps)

            if avg_type_code == 0:
                if strike_type_code == 0:
                    x1 = disc * max(A1 - K, 0.0)
                    x2 = disc * max(A2 - K, 0.0)
                    y1 = disc * max(G1 - K, 0.0)
                    y2 = disc * max(G2 - K, 0.0)
                else:
                    x1 = disc * max(S1 - A1, 0.0)
                    x2 = disc * max(S2 - A2, 0.0)
                    y1 = disc * max(S1 - G1, 0.0)
                    y2 = disc * max(S2 - G2, 0.0)
            else:
                if strike_type_code == 0:
                    x1 = disc * max(G1 - K, 0.0)
                    x2 = disc * max(G2 - K, 0.0)
                    y1 = disc * G1
                    y2 = disc * G2
                else:
                    x1 = disc * max(S1 - G1, 0.0)
                    x2 = disc * max(S2 - G2, 0.0)
                    y1 = disc * (S1 - G1)
                    y2 = disc * (S2 - G2)

            x_pair = 0.5 * (x1 + x2)
            y_pair = 0.5 * (y1 + y2)
            acc += x_pair + c_hat * (y_pair - mu_y)

        estimates[rep] = acc / main_pairs

    return estimates


# ============================================================
# 5) Single benchmark estimator for arithmetic Asians
#    This is the recommended production benchmark line when no
#    deterministic closed-form exists for the arithmetic target.
# ============================================================

@njit(cache=True)
def mc_arithmetic_asian_single_benchmark_numba(
    S0,
    K,
    T,
    r,
    sigma,
    n_steps,
    n_paths,
    strike_type_code,
    pilot_paths,
    mu_y,
):
    dt = T / n_steps
    nudt = (r - 0.5 * sigma * sigma) * dt
    sigsdt = sigma * math.sqrt(dt)
    disc = math.exp(-r * T)

    if pilot_paths <= 0 or pilot_paths >= n_paths:
        pilot_paths = max(1, min(n_paths // 10, n_paths - 1))

    xp = np.empty(pilot_paths)
    yp = np.empty(pilot_paths)

    # Pilot stage
    for i in range(pilot_paths):
        S = S0
        sumS = 0.0
        sumLogS = 0.0
        for _step in range(n_steps):
            z = np.random.normal()
            S *= math.exp(nudt + sigsdt * z)
            sumS += S
            sumLogS += math.log(S)

        A = sumS / n_steps
        G = math.exp(sumLogS / n_steps)

        if strike_type_code == 0:
            xp[i] = disc * max(A - K, 0.0)
            yp[i] = disc * max(G - K, 0.0)
        else:
            xp[i] = disc * max(S - A, 0.0)
            yp[i] = disc * max(S - G, 0.0)

    c_hat = estimate_cstar_numba(xp, yp)

    # Main stage
    main_paths = n_paths - pilot_paths
    if main_paths <= 0:
        main_paths = n_paths

    acc = 0.0
    for _ in range(main_paths):
        S = S0
        sumS = 0.0
        sumLogS = 0.0
        for _step in range(n_steps):
            z = np.random.normal()
            S *= math.exp(nudt + sigsdt * z)
            sumS += S
            sumLogS += math.log(S)

        A = sumS / n_steps
        G = math.exp(sumLogS / n_steps)

        if strike_type_code == 0:
            x = disc * max(A - K, 0.0)
            y = disc * max(G - K, 0.0)
        else:
            x = disc * max(S - A, 0.0)
            y = disc * max(S - G, 0.0)

        acc += x + c_hat * (y - mu_y)

    return acc / main_paths


# ============================================================
# 6) Python wrappers
# ============================================================

def mc_asian_replications_plain(
    S0,
    K,
    T,
    r,
    sigma,
    n_steps,
    paths_per_rep,
    n_replications,
    avg_type="arithmetic",
    strike_type="fixed",
):
    avg_code = 0 if avg_type == "arithmetic" else 1
    strike_code = 0 if strike_type == "fixed" else 1
    return mc_asian_replications_plain_numba(
        S0,
        K,
        T,
        r,
        sigma,
        n_steps,
        paths_per_rep,
        n_replications,
        avg_code,
        strike_code,
    )


def mc_asian_replications_av_cv(
    S0,
    K,
    T,
    r,
    sigma,
    n_steps,
    paths_per_rep,
    n_replications,
    pilot_pairs,
    avg_type="arithmetic",
    strike_type="fixed",
):
    avg_code = 0 if avg_type == "arithmetic" else 1
    strike_code = 0 if strike_type == "fixed" else 1

    if avg_type == "arithmetic":
        # Strong control: matching geometric Asian option payoff.
        mu_y = geometric_asian_call_closed_form_discrete(
            S0=S0,
            K=K,
            T=T,
            r=r,
            sigma=sigma,
            n_steps=n_steps,
            strike_type=strike_type,
        )
    else:
        # Geometric target already has a deterministic closed-form reference.
        # Use simpler level/spread controls to further tighten repeated-MC histograms.
        if strike_type == "fixed":
            mu_y = expected_discounted_geometric_average(S0, T, r, sigma, n_steps)
        else:
            mu_y = S0 - expected_discounted_geometric_average(S0, T, r, sigma, n_steps)

    pairs_per_rep = paths_per_rep // 2
    if pairs_per_rep <= 1:
        raise ValueError("For AV+CV, paths_per_rep must be at least 4.")
    if pilot_pairs >= pairs_per_rep:
        raise ValueError("pilot_pairs must be smaller than paths_per_rep // 2.")

    return mc_asian_replications_av_cv_numba(
        S0,
        K,
        T,
        r,
        sigma,
        n_steps,
        pairs_per_rep,
        n_replications,
        pilot_pairs,
        avg_code,
        strike_code,
        mu_y,
    )



def asian_reference_price(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_steps: int,
    avg_type: str,
    strike_type: str,
    benchmark_mode: str = "auto",
    benchmark_paths: Optional[int] = None,
    benchmark_seed: int = 987654,
    benchmark_pilot_paths: Optional[int] = None,
):
    """
    Choose the reference line to be displayed for an Asian contract.

    Output
    ------
    Returns a tuple:
        (reference_value, reference_label, reference_detail)

    Updated policy
    --------------
    This project no longer *forces* a benchmark line for arithmetic Asians when
    no deterministic reference exists.

    Mode logic
    ----------
    benchmark_mode == "auto":
        - geometric Asian -> use the closed-form discrete geometric Asian value
        - arithmetic Asian -> return no reference line

    benchmark_mode == "closed_form_if_available":
        - geometric Asian -> use the closed form
        - arithmetic Asian -> return no reference line

    benchmark_mode == "benchmark_mc":
        - arithmetic Asian -> use a large AV+CV benchmark MC estimate if
          benchmark_paths is provided; otherwise return no reference line
        - geometric Asian -> still prefer the cleaner closed-form value

    Notes
    -----
    The function deliberately avoids presenting the tiny exact-tree Asian price
    as the default production reference, because that would be misleading for
    realistic monitoring counts.
    """
    if benchmark_mode not in {"auto", "closed_form_if_available", "benchmark_mc"}:
        raise ValueError(f"Unsupported Asian benchmark_mode: {benchmark_mode}")

    # Geometric Asians have a deterministic closed-form reference.
    if avg_type == "geometric":
        ref = geometric_asian_call_closed_form_discrete(
            S0=S0,
            K=K,
            T=T,
            r=r,
            sigma=sigma,
            n_steps=n_steps,
            strike_type=strike_type,
        )
        return ref, "Closed-form reference", f"Discrete geometric Asian closed form, n_steps={n_steps}"

    # Arithmetic Asians:
    # - under auto / closed_form_if_available, do not force a benchmark line;
    # - under benchmark_mc, allow an explicit large benchmark MC estimate.
    if benchmark_mode == "benchmark_mc" and benchmark_paths is not None and benchmark_paths > 0:
        mu_y = geometric_asian_call_closed_form_discrete(
            S0=S0,
            K=K,
            T=T,
            r=r,
            sigma=sigma,
            n_steps=n_steps,
            strike_type=strike_type,
        )
        strike_code = 0 if strike_type == "fixed" else 1

        seed_numba(benchmark_seed)

        ref = mc_arithmetic_asian_single_benchmark_numba(
            S0=S0,
            K=K,
            T=T,
            r=r,
            sigma=sigma,
            n_steps=n_steps,
            n_paths=benchmark_paths,
            strike_type_code=strike_code,
            pilot_paths=benchmark_pilot_paths if benchmark_pilot_paths is not None else max(1000, benchmark_paths // 20),
            mu_y=mu_y,
        )
        return ref, "Benchmark MC", f"Large arithmetic AV+CV benchmark, n_paths={benchmark_paths}, control=matching geometric Asian"

    return None, None, None
