"""
option_pricing/__init__.py
==========================

Public API for the option_pricing package.
"""

from .common import (
    seed_numba,
    ci95_from_replications,
    timed_call,
    black_scholes_call_price,
    black_scholes_put_price,
)

from .vanilla import (
    crr_vanilla_option_price,
    vanilla_reference_price,
    vanilla_reference_prices,
    mc_vanilla_replications_plain,
    mc_vanilla_replications_av_cv,
)

from .barrier import (
    crr_barrier_call,
    mc_barrier_replications_plain,
    mc_barrier_replications_av_cv,
)

from .asian import (
    crr_asian_call_exact_toy,
    geometric_asian_call_closed_form_discrete,
    asian_reference_price,
    mc_asian_replications_plain,
    mc_asian_replications_av_cv,
)

from .lookback import (
    crr_lookback_call_exact,
    mc_lookback_replications_plain,
    mc_lookback_replications_av_cv,
)

from .plotting import plot_overlayed_histograms_with_ci

__all__ = [
    "seed_numba",
    "ci95_from_replications",
    "timed_call",
    "black_scholes_call_price",
    "black_scholes_put_price",
    "crr_vanilla_option_price",
    "vanilla_reference_price",
    "vanilla_reference_prices",
    "mc_vanilla_replications_plain",
    "mc_vanilla_replications_av_cv",
    "crr_barrier_call",
    "mc_barrier_replications_plain",
    "mc_barrier_replications_av_cv",
    "crr_asian_call_exact_toy",
    "geometric_asian_call_closed_form_discrete",
    "asian_reference_price",
    "mc_asian_replications_plain",
    "mc_asian_replications_av_cv",
    "crr_lookback_call_exact",
    "mc_lookback_replications_plain",
    "mc_lookback_replications_av_cv",
    "plot_overlayed_histograms_with_ci",
]
