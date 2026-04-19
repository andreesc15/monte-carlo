"""
plotting.py
===========

This module holds the plotting logic for overlayed Monte Carlo histograms.

Design goal
-----------
The histogram is not a histogram of raw path payoffs. It is a histogram of
*repeated Monte Carlo price estimates*. That is the correct object to compare
against the 95% confidence interval for the estimator mean.

Visual conventions
------------------
- Blue family = plain Monte Carlo
- Orange family = AV+CV Monte Carlo
- Darker shade inside each 95% CI
- Lighter shade outside each 95% CI
- Optional reference lines may be shown for deterministic / benchmark values.
  The function supports either:
    * a single reference_value + reference_label, or
    * a list of dictionaries passed as `reference_lines`.
"""

import numpy as np
import matplotlib.pyplot as plt

from .common import ci95_from_replications


def _compute_readable_bins(values, bins_mode="fd", min_bins=35, max_bins=80):
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return 10
    if isinstance(bins_mode, int):
        return max(5, bins_mode)
    if bins_mode == "sqrt":
        return int(np.clip(np.sqrt(values.size), min_bins, max_bins))

    q25, q75 = np.percentile(values, [25, 75])
    iqr = q75 - q25
    if iqr <= 0:
        return int(np.clip(np.sqrt(values.size), min_bins, max_bins))

    h = 2.0 * iqr / np.cbrt(values.size)
    if h <= 0:
        return int(np.clip(np.sqrt(values.size), min_bins, max_bins))

    nbins = int(np.ceil((values.max() - values.min()) / h))
    return int(np.clip(max(nbins, 5), min_bins, max_bins))


def _normalize_reference_lines(reference_value=None, reference_label="Reference", reference_lines=None):
    """
    Normalize reference-line input into a list of dictionaries.

    Accepted forms
    --------------
    1. reference_value=<float>, reference_label=<str>
    2. reference_lines=[{"value": ..., "label": ..., "color": ..., "linestyle": ...}, ...]
    """
    if reference_lines is not None:
        normalized = []
        for item in reference_lines:
            if item is None or item.get("value") is None:
                continue
            normalized.append({
                "value": item["value"],
                "label": item.get("label", "Reference"),
                "color": item.get("color", "black"),
                "linestyle": item.get("linestyle", "--"),
                "linewidth": item.get("linewidth", 2.0),
            })
        return normalized

    if reference_value is None:
        return []

    return [{
        "value": reference_value,
        "label": reference_label,
        "color": "black",
        "linestyle": "--",
        "linewidth": 2.0,
    }]



def plot_overlayed_histograms_with_ci(
    plain_estimates,
    vr_estimates,
    reference_value=None,
    title="",
    output_path=None,
    pdf=None,
    reference_label="Reference",
    reference_lines=None,
    bins_mode="fd",
    min_bins=35,
    max_bins=80,
):
    """
    Create one overlayed histogram figure for plain MC vs AV+CV MC.

    Inputs
    ------
    plain_estimates : array of repeated plain-MC price estimates
    vr_estimates    : array of repeated variance-reduced price estimates
    reference_value : optional single deterministic / benchmark value
    reference_lines : optional list of multiple reference lines
    title           : plot title

    Statistical logic
    -----------------
    Each input array is summarized by:
    - mean,
    - standard deviation,
    - and 95% CI for the replication mean.
    """
    plain_stats = ci95_from_replications(plain_estimates)
    vr_stats = ci95_from_replications(vr_estimates)
    refs = _normalize_reference_lines(reference_value, reference_label, reference_lines)

    all_vals = np.concatenate([plain_estimates, vr_estimates])
    n_bins = _compute_readable_bins(all_vals, bins_mode=bins_mode, min_bins=min_bins, max_bins=max_bins)
    bins = np.histogram_bin_edges(all_vals, bins=n_bins)

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    _, _, patches_plain = ax.hist(
        plain_estimates,
        bins=bins,
        alpha=0.32,
        edgecolor="white",
        linewidth=0.5,
        label=f"Plain MC (mean={plain_stats['mean']:.6f})",
    )
    for patch, left, right in zip(patches_plain, bins[:-1], bins[1:]):
        center = 0.5 * (left + right)
        if plain_stats["ci_low"] <= center <= plain_stats["ci_high"]:
            patch.set_facecolor("#0b4ea2")
        else:
            patch.set_facecolor("#83b0ff")

    _, _, patches_vr = ax.hist(
        vr_estimates,
        bins=bins,
        alpha=0.32,
        edgecolor="white",
        linewidth=0.5,
        label=f"AV+CV MC (mean={vr_stats['mean']:.6f})",
    )
    for patch, left, right in zip(patches_vr, bins[:-1], bins[1:]):
        center = 0.5 * (left + right)
        if vr_stats["ci_low"] <= center <= vr_stats["ci_high"]:
            patch.set_facecolor("#b85b00")
        else:
            patch.set_facecolor("#ffcc8c")

    ax.axvspan(
        plain_stats["ci_low"], plain_stats["ci_high"],
        alpha=0.07, color="#0b4ea2",
        label=f"Plain 95% CI [{plain_stats['ci_low']:.6f}, {plain_stats['ci_high']:.6f}]",
    )
    ax.axvspan(
        vr_stats["ci_low"], vr_stats["ci_high"],
        alpha=0.07, color="#b85b00",
        label=f"AV+CV 95% CI [{vr_stats['ci_low']:.6f}, {vr_stats['ci_high']:.6f}]",
    )

    ax.axvline(plain_stats["mean"], color="#0b4ea2", linestyle="-", linewidth=1.7)
    ax.axvline(vr_stats["mean"], color="#b85b00", linestyle="-", linewidth=1.7)

    for ref in refs:
        ax.axvline(
            ref["value"],
            color=ref["color"],
            linestyle=ref["linestyle"],
            linewidth=ref["linewidth"],
            label=f"{ref['label']} = {ref['value']:.6f}",
        )

    ax.set_title(title)
    ax.set_xlabel("Repeated Monte Carlo price estimates")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(fontsize=8, ncols=1)

    footer = (
        f"Plain MC 95% CI = [{plain_stats['ci_low']:.6f}, {plain_stats['ci_high']:.6f}] | "
        f"AV+CV MC 95% CI = [{vr_stats['ci_low']:.6f}, {vr_stats['ci_high']:.6f}]"
    )
    if len(refs) > 0:
        footer += " | " + " | ".join([f"{ref['label']} = {ref['value']:.6f}" for ref in refs])

    fig.text(0.02, 0.01, footer, fontsize=9)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    if pdf is not None:
        pdf.savefig(fig)
    if output_path is not None:
        fig.savefig(output_path, dpi=180, bbox_inches="tight")

    plt.close(fig)
