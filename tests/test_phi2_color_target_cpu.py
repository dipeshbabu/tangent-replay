from copy import deepcopy

import numpy as np

from analyses.phi2_color_target_audit import aggregate, audit_arm
from experiments.phi2_color_target_protocol import (
    DEADLINE, GROUP_COUNTS, initial_bank, neighborhood,
)


def test_neighbor_bank_is_reproducible_exact_density_and_unique():
    ranks = np.linspace(-1, 1, 96)
    start = initial_bank(ranks, 42)
    used = {np.packbits(mask).tobytes() for mask in start}
    round_two = neighborhood(start[0], 2, 42, used.copy())
    assert np.array_equal(round_two, neighborhood(start[0], 2, 42, used.copy()))
    assert np.all(np.sum(round_two != start[0], axis=1) == 2)
    assert {np.packbits(mask).tobytes() for mask in round_two}.isdisjoint(used)


def test_independent_audit_rejects_bad_proposal_and_preserves_fidelity_misses(tmp_path):
    ranks = np.linspace(-1, 1, 96)
    masks = initial_bank(ranks, 77)
    canonical = np.repeat(np.arange(len(masks), dtype=np.float32)[None, :], 2, axis=0)
    correct = np.tile(np.array([[0, 1]], dtype=np.float32), (5, 1))
    wrong = correct[:, ::-1]
    group = {kind: [{"labels": [1, 0]}] * 5 for kind in ("validation", "test")}
    run = {"seconds": 30.0, "winner": 0, "stop": "validation_reached", "memory_delta": 0, "rounds": [
        {"round": 1, "count": len(masks), "winner": 0, "start_seconds": 2.0, "admission_estimate": 8.0,
         "end_seconds": 16.0, "validation": {"agreement": 5, "accuracy": 5, "full_accuracy": 5, "n": 5}}
    ]}
    raw = {"masks": masks, "ranks": ranks, "values": canonical, "targets": np.zeros(2),
           "validation_0_circuit": correct, "validation_0_full": correct}
    np.savez(tmp_path / "reference.npz", canonical=canonical, targets=np.zeros(2),
             test_0_actual=wrong, test_0_circuit=wrong, test_0_full=correct)
    with np.load(tmp_path / "reference.npz") as saved:
        result = audit_arm(run, raw, saved, 0, group, 77)
        assert result["qualified"] and not result["target_confirmed"]
        assert result["restricted_seconds"] == DEADLINE
        altered = dict(raw, masks=masks[::-1])
        assert not audit_arm(run, altered, saved, 0, group, 77)["qualified"]
    qualified = {"state": "qualified", "arms": {"0": result, "1": result}}
    pairs = [deepcopy(qualified) for _ in range(GROUP_COUNTS["confirmation"])]
    assert not aggregate(pairs)["joint_pass"]
    pairs[0] = {"state": "incomplete"}
    assert aggregate(pairs) is None


def test_joint_criterion_requires_savings_and_target_attainment():
    test = {"agreement": 4, "accuracy": 4, "n": 5}
    arms = {str(arm): {"target_confirmed": True, "test": test, "restricted_seconds": elapsed}
            for arm, elapsed in enumerate((60, 30))}
    pairs = [{"state": "qualified", "arms": deepcopy(arms)} for _ in range(GROUP_COUNTS["confirmation"])]
    assert aggregate(pairs)["joint_pass"]
    for pair in pairs[:3]:
        pair["arms"]["1"].update(target_confirmed=False, restricted_seconds=DEADLINE)
    assert not aggregate(pairs)["joint_pass"]
