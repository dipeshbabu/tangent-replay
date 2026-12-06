"""Paired workflow bootstrap summaries for the Pythia compiler study."""
from __future__ import annotations

import numpy as np


def _paired_arrays(native, compiled):
    native = np.asarray(native, dtype=np.float64)
    compiled = np.asarray(compiled, dtype=np.float64)
    if native.ndim != 1 or compiled.ndim != 1 or native.shape != compiled.shape or not native.size:
        raise ValueError("Paired observations must be nonempty one-dimensional arrays of equal length.")
    if not np.isfinite(native).all() or not np.isfinite(compiled).all():
        raise ValueError("Every paired workflow observation must be finite. Missing or failed cells cannot be dropped.")
    if np.any(native < 0) or np.any(compiled < 0):
        raise ValueError("Elapsed times and candidate counts must be nonnegative.")
    return native, compiled


def _bootstrap_indices(groups, confidence, seed, draws):
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("Confidence must be finite and strictly between zero and one.")
    if not isinstance(draws, (int, np.integer)) or isinstance(draws, bool) or draws < 1:
        raise ValueError("The bootstrap draw count must be a positive integer.")
    return np.random.default_rng(seed).integers(0, groups, size=(draws, groups))


def _percentile_interval(values, confidence):
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(values, (tail, 1 - tail), method="linear")
    return float(lower), float(upper)


def paired_interval(native, compiled, confidence=0.9833333333333333,
                    seed=761118, draws=20000):
    """Summarize compiled-minus-native elapsed time over paired workflows.

    Callers supply one observation per independent group after averaging its
    timing repetitions. No observations are filtered by this function.
    """
    native, compiled = _paired_arrays(native, compiled)
    indices = _bootstrap_indices(len(native), confidence, seed, draws)
    difference = compiled - native
    bootstrap = difference[indices].mean(axis=1)
    lower, upper = _percentile_interval(bootstrap, confidence)
    mean_native = float(native.mean())
    mean_compiled = float(compiled.mean())
    reduction = 1 - mean_compiled / mean_native if mean_native else None
    return {
        "paired_mean_difference": float(difference.mean()),
        "lower": lower,
        "upper": upper,
        "mean_native": mean_native,
        "mean_compiled": mean_compiled,
        "elapsed_time_reduction": reduction,
        "elapsed_time_reduction_percent": 100 * reduction if reduction is not None else None,
        "independent_groups": len(native),
        "confidence": float(confidence),
        "draws": int(draws),
        "seed": int(seed),
        "method": "Paired workflow percentile bootstrap",
        "status": "ok" if reduction is not None else "elapsed_reduction_undefined_zero_native_mean",
    }


def count_ratio_interval(native_counts, compiled_counts, confidence=0.9833333333333333,
                         seed=761118, draws=20000):
    """Estimate the ratio of total compiled to total native qualified counts.

    A zero denominator in any bootstrap draw leaves the interval undefined.
    The undefined draws are counted explicitly and never discarded.
    """
    native, compiled = _paired_arrays(native_counts, compiled_counts)
    indices = _bootstrap_indices(len(native), confidence, seed, draws)
    native_total = float(native.sum())
    compiled_total = float(compiled.sum())
    native_resamples = native[indices].sum(axis=1)
    compiled_resamples = compiled[indices].sum(axis=1)
    zero_denominators = int(np.count_nonzero(native_resamples == 0))
    lower = upper = None
    if native_total == 0:
        ratio = None
        status = "undefined_zero_native_total"
    else:
        ratio = compiled_total / native_total
        if zero_denominators:
            status = "undefined_interval_zero_denominator_resamples"
        else:
            lower, upper = _percentile_interval(compiled_resamples / native_resamples, confidence)
            status = "ok"
    return {
        "ratio": ratio,
        "lower": lower,
        "upper": upper,
        "total_native": native_total,
        "total_compiled": compiled_total,
        "mean_native": float(native.mean()),
        "mean_compiled": float(compiled.mean()),
        "independent_groups": len(native),
        "confidence": float(confidence),
        "draws": int(draws),
        "seed": int(seed),
        "zero_denominator_resamples": zero_denominators,
        "resamples_discarded": 0,
        "method": "Paired workflow percentile bootstrap of total-count ratios",
        "status": status,
    }

