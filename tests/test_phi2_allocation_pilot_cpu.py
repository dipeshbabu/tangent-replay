import json

import numpy as np
import pytest
import torch
from transformers import PhiConfig, PhiForCausalLM

from analyses.phi2_allocation_pilot_summary import compare, load, summarize
from experiments import phi2_allocation_pilot_protocol as protocol
from experiments import phi2_allocation_pilot_study as study
from experiments.phi_compiler_study import LiteralReference, ParallelPhi, contrast, numpy, save_json
from tangent_replay.pythia_packed_compiler_v1 import evaluate_packed


def test_prompts_score_only_the_splits_that_include_them():
    assert [protocol.masks_needed(i) for i in range(8)] == [2560, 2560, 1280, 1280, 640, 640, 640, 640]


def test_setup_makes_extra_prompts_cost_more_than_a_proportional_cut():
    two, _ = protocol.affordable(2, 2.0, 5.0, 0.05)
    eight, _ = protocol.affordable(8, 2.0, 5.0, 0.05)
    assert (two, eight) == (672, 96)
    assert protocol.affordable(8, 2.0, 20.0, 0.05) == (0, False)
    assert protocol.affordable(2, 0.0, 0.0, 1e-4) == (2560, True)


def test_more_prompts_can_change_the_choice_and_missing_scores_fail():
    values = np.array([[0.0, 0.5], [3.0, 0.5], [np.nan, 0.5]])
    targets = np.zeros(3)
    assert protocol.choose(values, targets, 1, 2) == 0
    assert protocol.choose(values, targets, 2, 2) == 1
    with pytest.raises(ValueError):
        protocol.choose(values, targets, 3, 2)
    assert protocol.choose(np.ones((2, 4)), np.zeros(2), 2, 4) == 0


def cpu_replay(ctx):
    return lambda masks: np.asarray(evaluate_packed(ctx, masks)["contrasts"], dtype=np.float32), lambda: None


def cpu_control(ctx):
    reference = LiteralReference(ctx, use_graph=False)
    return lambda masks: numpy(contrast(reference.run(masks), ctx.labels)), reference.close


def test_group_runs_end_to_end_and_summarizes(monkeypatch, tmp_path):
    for prompts, cap in {1: 64, 2: 64, 4: 32, 8: 16}.items():
        monkeypatch.setitem(protocol.CAPS, prompts, cap)
    torch.manual_seed(1217)
    model = ParallelPhi(PhiForCausalLM(PhiConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, _attn_implementation="eager")).eval())
    rng = np.random.default_rng(3)
    records = []
    for _ in range(12):
        ids = rng.integers(1, 100, 9).tolist()
        records.append({"input_ids": ids, "donor_input_ids": ids[:5] + [ids[5] + 1] + ids[6:], "labels": [4, 15]})
    for number in range(2):
        group = {"group": number, "template": "t", "discovery": records[:8], "heldout": records[8:]}
        with torch.no_grad():
            summary, arrays = study.run_group(model, group, cpu_replay, cpu_control)
        assert summary["qualified"], summary["native_error"]
        # Scores exist exactly where some split needs them.
        assert np.isfinite(arrays["values"]).sum(axis=2).tolist() == [[64, 64, 32, 32, 16, 16, 16, 16]] * 2
        for pick in summary["picks"]:
            bank = protocol.RANKINGS.index(pick["ranking"])
            assert np.array_equal(arrays["circuits"][pick["circuit"]], arrays["banks"][bank][pick["index"]])
            assert pick["index"] < pick["masks"]
        np.savez_compressed(tmp_path / f"group-{number:02d}.npz", **arrays)
        save_json(tmp_path / f"group-{number:02d}.json", summary)
    result = summarize(load(tmp_path))
    json.dumps(result)
    assert result["groups"] == result["qualified_groups"] == 2
    # At these caps both arms afford every mask, so they must pick the same circuits.
    assert all(row["mean"] == 0 for row in result["same_split_replay_minus_nnsight"].values())


def test_interval_covers_the_paired_mean():
    result = compare(np.array([0.9, 0.8, 0.7]), np.array([0.8, 0.8, 0.5]))
    assert result["mean"] == pytest.approx(0.1)
    assert result["low"] <= result["mean"] <= result["high"]
    assert compare(None, np.ones(3)) is None
