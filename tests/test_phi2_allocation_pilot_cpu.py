import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import PhiConfig, PhiForCausalLM

from analyses import phi2_allocation_pilot_summary as summary_module
from analyses.phi2_allocation_pilot_summary import compare, load, summarize
from experiments import phi2_allocation_pilot_protocol as protocol
from experiments import phi2_allocation_pilot_study as study
from experiments.phi_compiler_study import LiteralReference, ParallelPhi, contrast, numpy, save_json
from tangent_replay.pythia_packed_compiler_v1 import evaluate_packed


def test_prompts_score_only_the_splits_that_include_them():
    assert [protocol.masks_needed(i) for i in range(8)] == [4096, 4096, 2048, 2048, 1024, 1024, 1024, 1024]


def test_estimate_follows_the_timed_admission_rule():
    # The first chunk ends at 16 s. Later ones start while elapsed + 8 + 1.35 * 3.4 <= 90.
    assert protocol.affordable(2, 10.0, 6.0, 3.4) == (20 * protocol.CHUNK, False)
    assert protocol.affordable(2, 80.0, 6.0, 3.4) == (0, False)
    assert protocol.affordable(8, 10.0, 0.1, 0.1) == (protocol.CAPS[8], True)


def test_each_ranking_is_charged_its_own_chunk_times():
    prompt = [[9.0, 1.0, 3.0, 50.0], [2.0, 4.0, 6.0, 50.0]]
    # Both searches pay for capture once. Chunks past the shared timing prefix are ignored.
    assert protocol.search_seconds([prompt, prompt], 0) == (18.0, 4.0)
    assert protocol.search_seconds([prompt, prompt], 1) == (18.0, 10.0)


def test_failed_groups_are_named_and_kept(tmp_path):
    for number, qualified in enumerate((True, False)):
        (tmp_path / f"group-{number:02d}.json").write_text(json.dumps({"qualified": qualified}))
    assert study.failed_groups(tmp_path) == ["group-01"]


def fake_assignment():
    count = iter(range(1, 10**6))
    def record():
        return {"input_ids": [next(count)], "donor_input_ids": [next(count)]}
    return {"groups": [{"group": i, "template": f"t{i % 10}", "discovery": [record() for _ in range(8)],
                        "heldout": [record() for _ in range(32)]} for i in range(20)]}


def test_assignment_refuses_overlap_repeats_and_missing_groups(tmp_path):
    spec, prior = fake_assignment(), tmp_path / "prior.json"
    prior.write_text(json.dumps({"study": [{"input_ids": [10**7], "donor_input_ids": [10**7 + 1]}]}))
    protocol.check_assignment(spec, [prior])
    with pytest.raises(ValueError, match="required"):
        protocol.check_assignment(spec, [])
    with pytest.raises(ValueError, match="two groups"):
        protocol.check_assignment({"groups": spec["groups"][:19]}, [prior])
    # A donor reused as an earlier recipient still counts.
    reused = spec["groups"][3]["heldout"][5]["donor_input_ids"]
    prior.write_text(json.dumps({"study": [{"input_ids": reused, "donor_input_ids": [10**7]}]}))
    with pytest.raises(ValueError, match="repeats 1 token"):
        protocol.check_assignment(spec, [prior])
    prior.write_text(json.dumps({"study": []}))
    with pytest.raises(ValueError, match="no earlier prompts"):
        protocol.check_assignment(spec, [prior])
    spec["groups"][0]["heldout"][0] = spec["groups"][1]["discovery"][0]
    with pytest.raises(ValueError, match="repeats a prompt"):
        protocol.check_assignment(spec, [prior])


def test_unreleased_memory_fails_the_group():
    limit = study.RESTORATION_ALLOWANCE
    assert study.finish_group({"qualified": True}, 1.0, limit)["qualified"]
    assert not study.finish_group({"qualified": True}, 1.0, limit + 1)["qualified"]
    assert not study.finish_group({"qualified": False}, 1.0, 0)["qualified"]


def test_more_prompts_can_change_the_choice_and_missing_scores_fail():
    values = np.array([[0.0, 0.5], [3.0, 0.5], [np.nan, 0.5]])
    targets = np.zeros(3)
    assert protocol.choose(values, targets, 1, 2) == 0
    assert protocol.choose(values, targets, 2, 2) == 1
    with pytest.raises(ValueError):
        protocol.choose(values, targets, 3, 2)
    assert protocol.choose(np.ones((2, 4)), np.zeros(2), 2, 4) == 0


def test_attention_counts_as_skipped_only_without_heads():
    # Two layers of two heads and an MLP. Keeping only the MLP still skips attention.
    masks = np.array([[1, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0]], dtype=bool)
    assert protocol.attention_skipped(masks, 2) == 0.75


def test_batched_rounding_that_flips_the_choice_is_reported():
    exact = np.array([[0.100, 0.101, 0.5]] * 2)
    assert protocol.compare_batched(exact.copy(), exact, np.zeros(2))["same_choice"]
    batched = exact + np.array([0.002, 0.0, 0.0])
    row = protocol.compare_batched(batched, exact, np.zeros(2))
    assert not row["same_choice"] and row["exact_winner_rank"] == 1
    assert row["max_error"] == pytest.approx(0.002)


def test_batched_graph_pads_and_keeps_mask_order():
    nodes = 6
    ctx = SimpleNamespace(input_ids=torch.zeros(1, 3), donor_mlp=[None] * 2,
                          model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=2)))
    control = study.BatchedNNsight.__new__(study.BatchedNNsight)
    control.ctx, control.slot, control.output = ctx, torch.ones(4, 2, 3, dtype=torch.bool), torch.zeros(4)
    weights = 2.0 ** torch.arange(nodes)
    control.graph = SimpleNamespace(
        replay=lambda: control.output.copy_((control.slot.reshape(4, nodes) * weights).sum(dim=1)))
    masks = np.random.default_rng(0).random((10, nodes)) > 0.5
    assert np.array_equal(control.evaluate(masks), masks @ weights.numpy())


def test_batch_sizes_divide_the_timing_chunk():
    assert all(study.CHUNK % size == 0 for size in study.BATCHES)


def cpu_replay(ctx):
    return lambda masks: np.asarray(evaluate_packed(ctx, masks)["contrasts"], dtype=np.float32), lambda: None


def cpu_control(ctx):
    reference = LiteralReference(ctx, use_graph=False)
    return lambda masks: numpy(contrast(reference.run(masks), ctx.labels)), reference.close


def test_group_runs_end_to_end_and_summarizes(monkeypatch, tmp_path):
    for prompts, cap in {1: 64, 2: 64, 4: 48, 8: 48}.items():
        monkeypatch.setitem(protocol.CAPS, prompts, cap)
    for module in (protocol, study, summary_module):
        monkeypatch.setattr(module, "CHUNK", 16)
    for module in (protocol, study, summary_module):
        monkeypatch.setattr(module, "TIMING_MASKS", 48)
    monkeypatch.setattr(study, "BATCH_MASKS", 64)
    monkeypatch.setattr(summary_module, "COMMON_MASKS", 32)
    monkeypatch.setattr(study, "SKIP_DENSITIES", (0.20,))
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
        group = {"group": number, "template": f"t{number}", "discovery": records[:8], "heldout": records[8:]}
        with torch.no_grad():
            summary, arrays = study.run_group(model, group, cpu_replay, cpu_control, {8: cpu_control})
        assert summary["qualified"], summary["native_error"]
        # Scores exist exactly where some split needs them.
        assert np.isfinite(arrays["values"]).sum(axis=2).tolist() == [[64, 64, 48, 48, 48, 48, 48, 48]] * 2
        assert np.shape(summary["chunk_seconds"]["nnsight"]) == (8, 2, 3)
        assert arrays["batched_8"].shape == (2, 64)
        for pick in summary["picks"]:
            bank = protocol.RANKINGS.index(pick["ranking"])
            assert np.array_equal(arrays["circuits"][pick["circuit"]], arrays["banks"][bank][pick["index"]])
            assert pick["index"] < pick["masks"]
        np.savez_compressed(tmp_path / f"group-{number:02d}.npz", **arrays)
        save_json(tmp_path / f"group-{number:02d}.json", summary)
    result = summarize(load(tmp_path))
    json.dumps(result)
    assert result["batched_nnsight"]["8"]["groups_with_same_choice"] == 2
    assert 0 <= result["attention_skipped"]["0.20"] <= 1
    assert result["groups"] == 2 and not result["excluded_groups"]
    # The tiny caps bind, so the summary must not give a verdict.
    assert result["primary_capped_groups"] == [0, 1] and result["worth_confirming"] is None
    # At these caps both arms afford every mask, so they must pick the same circuits.
    assert all(row["mean"] == 0 for row in result["same_split_replay_minus_nnsight"].values())
    # Saved batched scores that no longer match the report are rejected.
    arrays["batched_8"] = arrays["batched_8"] + 1
    np.savez_compressed(tmp_path / "group-01.npz", **arrays)
    with pytest.raises(ValueError, match="differs from its saved scores"):
        load(tmp_path)


def saved_group(number, gain, qualified=True, capped=False):
    arm_picks = [{"kind": kind, "ranking": r, "prompts": k, "masks": 128, "capped": capped, "index": 0,
                  "circuit": int(kind == "replay" and (r, k) == (8, 8))}
                 for kind in protocol.ARMS for r in protocol.RANKINGS for k in protocol.CAPS]
    grid_picks = [{"kind": "grid", "ranking": r, "prompts": k, "masks": protocol.COMMON_MASKS, "index": 0,
                   "circuit": int(r == 8)} for r in protocol.RANKINGS for k in protocol.CAPS]
    outcome = np.array([[0.5], [0.5 + gain]])
    summary = {"group": number, "template": f"t{number % 10}", "qualified": qualified, "picks": arm_picks + grid_picks,
               "chunk_seconds": {arm: [[[1.0, 1.0, 1.0]] * 2] for arm in protocol.ARMS},
               "batched_nnsight": {}, "attention_skipped": {}}
    return summary, {"agree": outcome, "correct": outcome, "log_prob": outcome, "full_correct": np.ones(1)}


def test_verdict_needs_every_group_sound():
    good = [saved_group(i, 0.05) for i in range(20)]
    result = summarize(good)
    assert result["complete"] and result["worth_confirming"] is True
    assert summarize([saved_group(i, 0.01) for i in range(20)])["worth_confirming"] is False
    # One missing group, a smoke run and a one-per-template run are all descriptive.
    for partial in (good[:19], good[:1], good[:10]):
        assert not summarize(partial)["complete"] and summarize(partial)["worth_confirming"] is None
    failed = summarize(good[:19] + [saved_group(19, -0.5, qualified=False)])
    assert failed["excluded_groups"] == [19] and failed["worth_confirming"] is None
    assert failed["primary_replay_8_prompts_minus_2"]["mean"] == pytest.approx(0.05)
    assert summarize(good[:19] + [saved_group(19, 0.05, capped=True)])["worth_confirming"] is None
    with pytest.raises(ValueError, match="more than once"):
        summarize(good[:19] + [good[0]])


def test_one_template_driving_the_gain_is_visible():
    groups = [saved_group(i, 0.5 if i % 10 == 3 else 0.0) for i in range(20)]
    changes = summarize(groups)["primary_replay_8_prompts_minus_2"]["by_template"]
    assert changes["t3"] == pytest.approx(0.5) and sum(map(bool, changes.values())) == 1


def test_ranking_and_scoring_use_the_same_mask_count():
    result = summarize([saved_group(i, 0.05) for i in range(20)])
    assert result["better_ranking_only_at_512_masks"]["mean"] == pytest.approx(0.05)
    assert result["better_scoring_only_at_512_masks"]["mean"] == 0


def test_interval_covers_the_paired_mean():
    result = compare(dict(a=0.9, b=0.8, c=0.7), dict(a=0.8, b=0.8, c=0.5))
    assert result["mean"] == pytest.approx(0.1)
    assert result["low"] <= result["mean"] <= result["high"]
    assert compare(None, {"a": 1.0}) is None
