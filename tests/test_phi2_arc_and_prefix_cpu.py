"""CPU regressions for the ARC fidelity and paired prefix experiments."""

import json

import pytest

from analyses.phi2_arc_audit import audit, audit_development, summarize
from experiments.phi2_arc_protocol import (
    BINS,
    MODEL_REVISION,
    REVISION,
    STUDY_SETTINGS,
    TOKENIZER_SHA256,
    validate_assignment,
)
from experiments.phi2_prefix_packing_inputs import extended_pairs
from experiments.phi2_prefix_packing_study import cpu_check
from experiments.pythia_compiler_study.inputs import digest


def assignment():
    def group(index, pilot=False):
        stratum = "long" if index % 2 else "short"
        tokens = 64 if index % 2 else 6
        result = {"group": index, "first_arm": index // 2 % 2, "stratum": stratum}
        for role, size in (("discovery", 2), ("selection", 4), ("heldout", 12)):
            split = "train" if pilot else ("test" if role == "heldout" else "validation")
            result[role] = []
            for i in range(size):
                key = f"{pilot}/{index}/{role}/{i}"
                start = (
                    (1000 if pilot else 0)
                    + 40 * index
                    + {"discovery": 0, "selection": 5, "heldout": 12}[role]
                    + i
                )
                result[role].append(
                    {
                        "arc_id": key,
                        "question_key": key,
                        "source_split": split,
                        "stratum": stratum,
                        "input_ids": [start] + [1] * (tokens - 1),
                        "donor_input_ids": [start] + [2] * (tokens - 1),
                        "sequence_length": tokens,
                        "first_difference": 1,
                        "labels": [5, 6],
                        "choices": [5, 6, 7, 8],
                        "answer": "A",
                    }
                )
        return result

    return {
        "schema": "phi2_arc_fidelity_v1",
        "model_revision": MODEL_REVISION,
        "source_revision": REVISION,
        "settings": STUDY_SETTINGS,
        "inference": {"bootstrap_seed": 64499094, "bootstrap_draws": 50000},
        "tokenizer_sha256": TOKENIZER_SHA256,
        "prior_queries_excluded": list(range(96)),
        "strata_inclusive_token_lengths": {k: list(v) for k, v in BINS.items()},
        "assignment_uses_model_outputs": False,
        "pilots": [group(i, True) for i in range(2)],
        "groups": [group(i) for i in range(20)],
    }


def test_arc_roles_are_disjoint_and_order_is_balanced():
    plan = assignment()
    assert validate_assignment(plan)["unique_token_sequences"] == 792
    heldout = plan["groups"][0]["heldout"][0]
    heldout["donor_input_ids"] = plan["groups"][0]["discovery"][0]["input_ids"]
    with pytest.raises(AssertionError):
        validate_assignment(plan)
    plan = assignment()
    plan["groups"][0]["first_arm"] = 1
    with pytest.raises(AssertionError):
        validate_assignment(plan)


def test_incomplete_run_has_no_population_estimate(tmp_path):
    plan = assignment()
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(plan))
    runtime = {
        "inputs_sha256": digest(path),
        "gpu": "NVIDIA GeForce RTX 3090",
        "torch": "2.6.0+cu124",
        "transformers": "4.46.3",
        "nnsight": "0.5.15",
    }
    (tmp_path / "runtime.json").write_text(json.dumps(runtime))
    result = audit(tmp_path, plan, digest(path))
    assert result["coverage"]["groups"] == {"incomplete": 20}
    assert result["inference"] is None


def test_development_gate_requires_both_predictions_and_complete_coverage(tmp_path):
    example = {"target": 0, "label_ids": [3, 4, 5, 6]}
    plan = {
        "minimum_correct_pairs": 60,
        "rows": [{"arc_id": str(i), "donor": example, "recipient": example} for i in range(96)],
    }
    good = {"label_logits": [1.0, 0.0, 0.0, 0.0], "vocabulary_top_token": 3}
    bad = {"label_logits": [0.0, 1.0, 0.0, 0.0], "vocabulary_top_token": 4}
    rows = [
        json.dumps({"arc_id": str(i), "recipient": good, "donor": good if i < 59 else bad})
        for i in range(96)
    ]
    (tmp_path / "terminal.json").write_text(json.dumps({"state": "complete", "pairs": 96}))
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(rows[:-1]))
    assert "gate_passed" not in audit_development(tmp_path, plan, "test")
    path.write_text("\n".join(rows))
    assert audit_development(tmp_path, plan, "test")["gate_passed"] is False


def test_capacity_gain_does_not_imply_fidelity():
    plan = assignment()
    groups = []
    for group in plan["groups"]:
        arms = [
            {
                "count": n,
                "agreement": 4,
                "accuracy": 3,
                "forced_choice_correct": 3,
                "full_correct": 9,
                "seconds": 50,
            }
            for n in (128, 256)
        ]
        groups.append(
            {
                "stratum": group["stratum"],
                "arms": arms,
                "same_selected_mask": True,
                "forced_choice_full_correct": 9,
                "audit_seconds": 1,
            }
        )
    result = summarize(groups, plan["inference"])
    assert result["capacity_ratio"] == 2
    assert result["fidelity_two_sided_interval_95"] == [0, 0]
    assert not result["higher_fidelity_established"]
    assert not result["secondary_joint_criterion_met"]


def test_length_controls_only_change_donor_prefix():
    prompt = {"input_ids": [3, 4, 5], "donor_input_ids": [3, 7, 5], "labels": [1, 2], "first_difference": 1}
    late, early = extended_pairs(prompt, 64, [9, 10], 12)
    assert late["input_ids"] == early["input_ids"]
    assert late["donor_input_ids"][1:] == early["donor_input_ids"][1:]
    assert late["first_difference"] == 62
    assert early["first_difference"] == 0


def test_all_four_prefix_schedules_preserve_scores():
    cpu_check()
