"""
main.py
=======

Orchestration layer for the option-pricing benchmark package.

Patched version
---------------
This version includes:
1. Progress prints per contract.
2. Partial CSV flush after each finished contract.
3. Optional contract filtering for smoke tests.
4. Safe default:
       lookback_reference_mode = "none"
   so the fragile exact recursive lookback toy tree is NOT forced by default.

Reference policy by family
--------------------------
- Vanilla European options:
    reference lines = Black-Scholes closed form + CRR lattice
    stochastic estimators = plain MC and AV+CV MC

- Barrier options:
    reference line = CRR lattice price
    stochastic estimators = plain MC and AV+CV MC

- Asian options:
    reference line =
        * closed-form discrete geometric Asian price, if available, or
        * no reference line by default for arithmetic Asians
      Optional large benchmark MC is still available if explicitly requested.

- Lookback options:
    default reference line = NONE
    optional reference line = toy exact path-enumeration CRR price
    stochastic estimators = plain MC and AV+CV MC
"""

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from option_pricing import (
    seed_numba,
    ci95_from_replications,
    timed_call,
    vanilla_reference_prices,
    mc_vanilla_replications_plain,
    mc_vanilla_replications_av_cv,
    crr_barrier_call,
    mc_barrier_replications_plain,
    mc_barrier_replications_av_cv,
    asian_reference_price,
    mc_asian_replications_plain,
    mc_asian_replications_av_cv,
    crr_lookback_call_exact,
    mc_lookback_replications_plain,
    mc_lookback_replications_av_cv,
    plot_overlayed_histograms_with_ci,
)


def _contract_matches_filter(family: str, contract_name: str, filters: Optional[Iterable[str]]) -> bool:
    """
    Return True if the contract should be kept under a simple substring filter.

    Example
    -------
    contract_filter=["vanilla", "up-and-out", "lookback"]
    """
    if not filters:
        return True

    haystack = f"{family} {contract_name}".lower()
    for item in filters:
        if str(item).lower() in haystack:
            return True
    return False


def run_overlay_plain_vs_vr_exotics(
    S0,
    K,
    T,
    r,
    sigma,
    B_up,
    B_down,
    N_crr_vanilla,
    N_crr_barrier,
    N_crr_path_dependent_toy,
    mc_steps,
    mc_paths_per_replication,
    mc_replications,
    pilot_pairs,
    seed=12345,
    output_dir="exotic_option_variance_reduction_output_v4",
    make_pdf=True,
    save_csv=True,
    asian_reference_mode="closed_form_if_available",
    asian_benchmark_paths=250000,
    asian_benchmark_pilot_paths=10000,
    lookback_reference_mode="none",   # <- PATCH: default no lookback toy tree
    histogram_bins_mode="fd",
    histogram_min_bins=35,
    histogram_max_bins=80,
    include_asian_toy_tree_column=False,
    contract_filter=None,
    flush_partial_csv=True,
):
    """
    Run the full reporting pipeline for vanilla, barrier, Asian, and lookback
    contracts.

    Parameters
    ----------
    lookback_reference_mode:
        "none"     -> do not draw any deterministic reference line for lookbacks
        "toy_tree" -> use exact recursive toy CRR lookback reference

    contract_filter:
        Optional iterable of substrings used to keep only a subset of contracts.
        Example: ["vanilla", "up-and-out", "lookback"]

    flush_partial_csv:
        If True, write a partial CSV after every finished contract.
    """
    if lookback_reference_mode not in {"none", "toy_tree"}:
        raise ValueError("lookback_reference_mode must be either 'none' or 'toy_tree'.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir.resolve()}", flush=True)

    contracts = [
        ("Vanilla European", "Call", {"option_type": "call"}),
        ("Vanilla European", "Put", {"option_type": "put"}),
        ("Barrier Call", "Up-and-Out", {"variant": "up-and-out", "B": B_up}),
        ("Barrier Call", "Up-and-In", {"variant": "up-and-in", "B": B_up}),
        ("Barrier Call", "Down-and-Out", {"variant": "down-and-out", "B": B_down}),
        ("Barrier Call", "Down-and-In", {"variant": "down-and-in", "B": B_down}),
        ("Asian Call", "Arithmetic Average, Fixed Strike", {"avg_type": "arithmetic", "strike_type": "fixed"}),
        ("Asian Call", "Geometric Average, Fixed Strike", {"avg_type": "geometric", "strike_type": "fixed"}),
        ("Asian Call", "Arithmetic Average, Floating Strike", {"avg_type": "arithmetic", "strike_type": "floating"}),
        ("Asian Call", "Geometric Average, Floating Strike", {"avg_type": "geometric", "strike_type": "floating"}),
        ("Lookback Call", "Fixed Strike", {"strike_type": "fixed"}),
        ("Lookback Call", "Floating Strike", {"strike_type": "floating"}),
    ]

    # Optional contract subset selection for smoke tests or family-only runs.
    contracts = [
        item for item in contracts
        if _contract_matches_filter(item[0], item[1], contract_filter)
    ]

    print(f"Contracts to run: {len(contracts)}", flush=True)

    rows = []
    pdf = PdfPages(output_dir / "overlay_histograms_plain_vs_vr.pdf") if make_pdf else None

    try:
        for idx, (family, contract_name, params) in enumerate(contracts, start=1):
            print(f"[{idx}/{len(contracts)}] START {family} — {contract_name}", flush=True)

            try:
                seed_numba(seed + idx)

                reference_value = None
                reference_label = None
                reference_detail = None
                reference_time = float("nan")
                extra_refs = []
                toy_tree_value = None
                toy_tree_detail = None

                if family == "Vanilla European":
                    refs, reference_time = timed_call(
                        vanilla_reference_prices,
                        S0, K, T, r, sigma, N_crr_vanilla, params["option_type"],
                    )

                    # Keep BS as the primary summary reference.
                    reference_value = refs["bs_value"]
                    reference_label = refs["bs_label"]
                    reference_detail = refs["bs_detail"]

                    extra_refs = [
                        {
                            "value": refs["bs_value"],
                            "label": "Black-Scholes",
                            "color": "black",
                            "linestyle": "--",
                            "linewidth": 2.0,
                        },
                        {
                            "value": refs["crr_value"],
                            "label": "CRR Lattice",
                            "color": "dimgray",
                            "linestyle": ":",
                            "linewidth": 2.0,
                        },
                    ]

                    plain_estimates, plain_time = timed_call(
                        mc_vanilla_replications_plain,
                        S0, K, T, r, sigma,
                        mc_paths_per_replication, mc_replications,
                        params["option_type"],
                    )
                    vr_estimates, vr_time = timed_call(
                        mc_vanilla_replications_av_cv,
                        S0, K, T, r, sigma,
                        mc_paths_per_replication, mc_replications,
                        pilot_pairs, params["option_type"],
                    )
                    mc_detail = (
                        f"{mc_replications} reps x {mc_paths_per_replication} terminal draws; "
                        f"pilot_pairs={pilot_pairs}"
                    )

                elif family == "Barrier Call":
                    reference_value, reference_time = timed_call(
                        crr_barrier_call,
                        S0, K, params["B"], T, r, sigma, N_crr_barrier, params["variant"],
                    )
                    reference_label = "Lattice"
                    reference_detail = f"CRR N={N_crr_barrier}"

                    plain_estimates, plain_time = timed_call(
                        mc_barrier_replications_plain,
                        S0, K, params["B"], T, r, sigma,
                        mc_steps, mc_paths_per_replication, mc_replications,
                        params["variant"],
                    )
                    vr_estimates, vr_time = timed_call(
                        mc_barrier_replications_av_cv,
                        S0, K, params["B"], T, r, sigma,
                        mc_steps, mc_paths_per_replication, mc_replications,
                        pilot_pairs, params["variant"],
                    )
                    mc_detail = (
                        f"{mc_replications} reps x {mc_paths_per_replication} paths x {mc_steps} steps; "
                        f"pilot_pairs={pilot_pairs}"
                    )

                elif family == "Asian Call":
                    reference_value, reference_label, reference_detail = asian_reference_price(
                        S0=S0,
                        K=K,
                        T=T,
                        r=r,
                        sigma=sigma,
                        n_steps=mc_steps,
                        avg_type=params["avg_type"],
                        strike_type=params["strike_type"],
                        benchmark_mode=asian_reference_mode,
                        benchmark_paths=asian_benchmark_paths,
                        benchmark_seed=seed + 10_000 + idx,
                        benchmark_pilot_paths=asian_benchmark_pilot_paths,
                    )
                    reference_time = float("nan")

                    plain_estimates, plain_time = timed_call(
                        mc_asian_replications_plain,
                        S0, K, T, r, sigma,
                        mc_steps, mc_paths_per_replication, mc_replications,
                        params["avg_type"], params["strike_type"],
                    )
                    vr_estimates, vr_time = timed_call(
                        mc_asian_replications_av_cv,
                        S0, K, T, r, sigma,
                        mc_steps, mc_paths_per_replication, mc_replications,
                        pilot_pairs, params["avg_type"], params["strike_type"],
                    )

                    if include_asian_toy_tree_column:
                        from option_pricing import crr_asian_call_exact_toy

                        toy_tree_value, _ = timed_call(
                            crr_asian_call_exact_toy,
                            S0, K, T, r, sigma, N_crr_path_dependent_toy,
                            params["avg_type"], params["strike_type"], False,
                        )
                        toy_tree_detail = f"Toy exact path-enum CRR N={N_crr_path_dependent_toy}"

                    mc_detail = (
                        f"{mc_replications} reps x {mc_paths_per_replication} paths x {mc_steps} steps; "
                        f"pilot_pairs={pilot_pairs}"
                    )

                else:
                    # ---------------------------------------------------------
                    # PATCH: Lookback reference is OPTIONAL.
                    # Default mode = "none", so no fragile recursive toy tree is
                    # forced before MC starts.
                    # ---------------------------------------------------------
                    if lookback_reference_mode == "toy_tree":
                        reference_value, reference_time = timed_call(
                            crr_lookback_call_exact,
                            S0, K, T, r, sigma, N_crr_path_dependent_toy,
                            params["strike_type"],
                        )
                        reference_label = "Lattice"
                        reference_detail = f"Exact CRR path-enum N={N_crr_path_dependent_toy}"
                    else:
                        reference_value = None
                        reference_label = None
                        reference_detail = None
                        reference_time = float("nan")

                    plain_estimates, plain_time = timed_call(
                        mc_lookback_replications_plain,
                        S0, K, T, r, sigma,
                        mc_steps, mc_paths_per_replication, mc_replications,
                        params["strike_type"],
                    )
                    vr_estimates, vr_time = timed_call(
                        mc_lookback_replications_av_cv,
                        S0, K, T, r, sigma,
                        mc_steps, mc_paths_per_replication, mc_replications,
                        pilot_pairs, params["strike_type"],
                    )
                    mc_detail = (
                        f"{mc_replications} reps x {mc_paths_per_replication} paths x {mc_steps} steps; "
                        f"pilot_pairs={pilot_pairs}"
                    )

                plain_stats = ci95_from_replications(plain_estimates)
                vr_stats = ci95_from_replications(vr_estimates)

                row = {
                    "Family": family,
                    "Contract": contract_name,
                    "Reference Price": reference_value,
                    "Reference Label": reference_label,
                    "Reference Detail": reference_detail,
                    "Plain MC Mean": plain_stats["mean"],
                    "Plain MC CI Low": plain_stats["ci_low"],
                    "Plain MC CI High": plain_stats["ci_high"],
                    "Plain MC CI Width": 2.0 * plain_stats["half_width"],
                    "VR MC Mean": vr_stats["mean"],
                    "VR MC CI Low": vr_stats["ci_low"],
                    "VR MC CI High": vr_stats["ci_high"],
                    "VR MC CI Width": 2.0 * vr_stats["half_width"],
                    "Variance Reduction Ratio (sd_vr/sd_plain)": (
                        vr_stats["sd"] / plain_stats["sd"] if plain_stats["sd"] > 0 else float("nan")
                    ),
                    "Reference Inside Plain CI?": (
                        plain_stats["ci_low"] <= reference_value <= plain_stats["ci_high"]
                    ) if reference_value is not None else None,
                    "Reference Inside VR CI?": (
                        vr_stats["ci_low"] <= reference_value <= vr_stats["ci_high"]
                    ) if reference_value is not None else None,
                    "Abs(Reference-Plain Mean)": (
                        abs(reference_value - plain_stats["mean"])
                    ) if reference_value is not None else None,
                    "Abs(Reference-VR Mean)": (
                        abs(reference_value - vr_stats["mean"])
                    ) if reference_value is not None else None,
                    "Reference Time (s)": reference_time,
                    "Plain MC Time (s)": plain_time,
                    "VR MC Time (s)": vr_time,
                    "MC Detail": mc_detail,
                }

                if family == "Vanilla European":
                    bs_ref = extra_refs[0]["value"]
                    crr_ref = extra_refs[1]["value"]
                    row.update({
                        "BS Reference Price": bs_ref,
                        "CRR Reference Price": crr_ref,
                        "BS Reference Detail": "Black-Scholes closed form",
                        "CRR Reference Detail": f"CRR N={N_crr_vanilla}",
                        "BS Inside Plain CI?": plain_stats["ci_low"] <= bs_ref <= plain_stats["ci_high"],
                        "BS Inside VR CI?": vr_stats["ci_low"] <= bs_ref <= vr_stats["ci_high"],
                        "CRR Inside Plain CI?": plain_stats["ci_low"] <= crr_ref <= plain_stats["ci_high"],
                        "CRR Inside VR CI?": vr_stats["ci_low"] <= crr_ref <= vr_stats["ci_high"],
                        "Abs(BS-Plain Mean)": abs(bs_ref - plain_stats["mean"]),
                        "Abs(BS-VR Mean)": abs(bs_ref - vr_stats["mean"]),
                        "Abs(CRR-Plain Mean)": abs(crr_ref - plain_stats["mean"]),
                        "Abs(CRR-VR Mean)": abs(crr_ref - vr_stats["mean"]),
                    })

                if include_asian_toy_tree_column:
                    row["Asian Toy Tree Value"] = toy_tree_value
                    row["Asian Toy Tree Detail"] = toy_tree_detail

                rows.append(row)

                # Flush partial CSV after every finished contract.
                if save_csv and flush_partial_csv:
                    pd.DataFrame(rows).to_csv(
                        output_dir / "overlay_histogram_summary_partial.csv",
                        index=False,
                    )

                safe_name = f"{family}_{contract_name}".replace(" ", "_").replace(",", "").replace("-", "_")

                plot_overlayed_histograms_with_ci(
                    plain_estimates=plain_estimates,
                    vr_estimates=vr_estimates,
                    reference_value=reference_value,
                    reference_label=reference_label if reference_label is not None else "Reference",
                    reference_lines=extra_refs if len(extra_refs) > 0 else None,
                    title=f"{family} — {contract_name}",
                    output_path=output_dir / f"{safe_name}.png",
                    pdf=pdf,
                    bins_mode=histogram_bins_mode,
                    min_bins=histogram_min_bins,
                    max_bins=histogram_max_bins,
                )

                print(
                    f"[{idx}/{len(contracts)}] DONE  {family} — {contract_name} | "
                    f"plain={plain_stats['mean']:.6f}, vr={vr_stats['mean']:.6f}",
                    flush=True,
                )

            except Exception as e:
                # Emit contract-level debug info immediately, then re-raise.
                print(
                    f"[{idx}/{len(contracts)}] ERROR {family} — {contract_name}: {type(e).__name__}: {e}",
                    flush=True,
                )
                raise

        summary_df = pd.DataFrame(rows)

        if save_csv:
            summary_df.to_csv(output_dir / "overlay_histogram_summary.csv", index=False)

        return summary_df

    finally:
        if pdf is not None:
            pdf.close()


if __name__ == "__main__":
    # ---------------------------------------------------------
    # Market inputs
    # ---------------------------------------------------------
    S0 = 6675
    K = 6500
    T = 1.0
    r = 0.0475
    sigma = 0.2668

    # ---------------------------------------------------------
    # Barrier levels
    # ---------------------------------------------------------
    B_up = 7200
    B_down = 6000

    # ---------------------------------------------------------
    # Deterministic references
    # ---------------------------------------------------------
    N_crr_vanilla = 1000
    N_crr_barrier = 1000
    N_crr_path_dependent_toy = 20

    # ---------------------------------------------------------
    # Monte Carlo controls
    # ---------------------------------------------------------
    mc_steps = 1000
    mc_paths_per_replication = 1024
    mc_replications = 1024
    pilot_pairs = 200

    # ---------------------------------------------------------
    # Run
    # ---------------------------------------------------------
    summary = run_overlay_plain_vs_vr_exotics(
        S0=S0,
        K=K,
        T=T,
        r=r,
        sigma=sigma,
        B_up=B_up,
        B_down=B_down,
        N_crr_vanilla=N_crr_vanilla,
        N_crr_barrier=N_crr_barrier,
        N_crr_path_dependent_toy=N_crr_path_dependent_toy,
        mc_steps=mc_steps,
        mc_paths_per_replication=mc_paths_per_replication,
        mc_replications=mc_replications,
        pilot_pairs=pilot_pairs,
        seed=12345,
        output_dir="exotic_option_variance_reduction_output_v4_new",
        make_pdf=True,
        save_csv=True,
        asian_reference_mode="closed_form_if_available",
        asian_benchmark_paths=250000,
        asian_benchmark_pilot_paths=10000,
        lookback_reference_mode="none",   # <- PATCH ACTIVE HERE
        histogram_bins_mode="fd",
        histogram_min_bins=35,
        histogram_max_bins=80,
        include_asian_toy_tree_column=False,
        contract_filter=None,             # Example: ["vanilla", "lookback"]
        flush_partial_csv=True,
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 300)
    print(summary.to_string(index=False))