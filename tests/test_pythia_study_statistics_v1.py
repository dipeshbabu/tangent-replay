"""CPU checks for paired workflow uncertainty and undefined count ratios."""
import numpy as np
import pytest

from experiments.pythia_compiler_study.statistics import count_ratio_interval, paired_interval


def test_constant_paired_difference_and_elapsed_time_reduction():
    native = np.array([10.0, 12.0, 14.0, 16.0])
    result = paired_interval(native, native - 2, draws=1000)
    assert result["paired_mean_difference"] == -2
    assert result["lower"] == result["upper"] == -2
    assert result["mean_native"] == 13
    assert result["mean_compiled"] == 11
    assert result["elapsed_time_reduction"] == pytest.approx(2 / 13)
    assert result["elapsed_time_reduction_percent"] == pytest.approx(200 / 13)
    assert result["independent_groups"] == 4


@pytest.mark.parametrize("native,compiled", [
    ([], []), ([1], [1, 2]), ([[1, 2]], [[1, 2]]),
    ([1, np.nan], [1, 2]), ([1, 2], [1, np.inf]), ([-1, 2], [1, 2]),
])
def test_invalid_pairs_are_rejected_without_dropping_cells(native, compiled):
    with pytest.raises(ValueError):
        paired_interval(native, compiled, draws=20)
    with pytest.raises(ValueError):
        count_ratio_interval(native, compiled, draws=20)


def test_count_ratio_uses_total_counts_and_preserves_pairing():
    result = count_ratio_interval([10, 20, 30, 40], [20, 40, 60, 80], draws=1000)
    assert result["ratio"] == 2
    assert result["lower"] == result["upper"] == 2
    assert result["total_native"] == 100
    assert result["total_compiled"] == 200
    assert result["zero_denominator_resamples"] == 0
    assert result["resamples_discarded"] == 0


def test_all_zero_native_counts_have_an_undefined_ratio():
    result = count_ratio_interval([0, 0], [1, 3], draws=100)
    assert result["ratio"] is None
    assert result["lower"] is None and result["upper"] is None
    assert result["status"] == "undefined_zero_native_total"
    assert result["zero_denominator_resamples"] == 100
    assert result["resamples_discarded"] == 0


def test_zero_denominator_bootstrap_draws_are_reported_and_retained():
    result = count_ratio_interval([0, 4], [0, 8], seed=1, draws=1000)
    assert result["ratio"] == 2
    assert result["lower"] is None and result["upper"] is None
    assert result["status"] == "undefined_interval_zero_denominator_resamples"
    assert result["zero_denominator_resamples"] > 0
    assert result["resamples_discarded"] == 0


def test_zero_native_time_preserves_difference_and_marks_reduction_undefined():
    result = paired_interval([0, 0], [1, 3], draws=100)
    assert result["paired_mean_difference"] == 2
    assert result["elapsed_time_reduction"] is None
    assert result["elapsed_time_reduction_percent"] is None
    assert result["status"] == "elapsed_reduction_undefined_zero_native_mean"


@pytest.mark.parametrize("confidence,draws", [(0, 100), (1, 100), (np.nan, 100), (0.95, 0), (0.95, 2.5)])
def test_invalid_bootstrap_settings_are_rejected(confidence, draws):
    with pytest.raises(ValueError):
        paired_interval([1, 2], [2, 3], confidence=confidence, draws=draws)
    with pytest.raises(ValueError):
        count_ratio_interval([1, 2], [2, 3], confidence=confidence, draws=draws)

