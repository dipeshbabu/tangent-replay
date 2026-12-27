"""Reconstruct qualification, choices, clocks, and inference from saved ARC vectors."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np

from analyses.phi2_selection_rerank_audit import audit_group
from experiments.phi2_arc_protocol import validate_assignment
from experiments.pythia_compiler_study.inputs import digest


def read(path):
    return json.loads(path.read_bytes())


def audit_development(output, plan, checksum):
    assert plan["minimum_correct_pairs"] == 60
    raw_results = output / "results.jsonl"
    records = (
        [json.loads(line) for line in raw_results.read_text(encoding="utf-8").splitlines()]
        if raw_results.exists()
        else []
    )
    assert len({row["arc_id"] for row in records}) == len(records)
    assert len(records) <= len(plan["rows"]) == 96
    variants = ("recipient", "donor")
    correct = dict.fromkeys(variants, 0)
    top_token_matches = dict.fromkeys(variants, 0)
    correct_pairs = 0
    for declared, measured in zip(plan["rows"], records):
        assert declared["arc_id"] == measured["arc_id"]
        outcome = {}
        for variant in variants:
            values = measured[variant]["label_logits"]
            assert len(values) == 4 and all(isfinite(value) for value in values)
            expected = declared[variant]["target"]
            outcome[variant] = max(range(4), key=values.__getitem__) == expected
            correct[variant] += outcome[variant]
            target_id = declared[variant]["label_ids"][expected]
            top_token_matches[variant] += measured[variant]["vocabulary_top_token"] == target_id
        correct_pairs += all(outcome.values())
    if (output / "exit").exists():
        status = int((output / "exit").read_text(encoding="utf-8"))
    else:
        terminal = output / "terminal.json"
        status = 0 if terminal.exists() and read(terminal) == {"state": "complete", "pairs": 96} else 1
    summary = {
        "scope": "development train sample; no circuit or held-out prompts evaluated",
        "planned_pairs": len(plan["rows"]),
        "audited_pairs": len(records),
        "exit_status": status,
        "qualification_threshold_pairs": plan["minimum_correct_pairs"],
        "assignment_sha256": checksum,
    }
    if status == 0 and len(records) == len(plan["rows"]):
        summary.update(
            {
                "correct_among_four_choices": correct,
                "correct_on_both_prompts": correct_pairs,
                "top_vocabulary_token_matches": top_token_matches,
                "gate_passed": correct_pairs >= plan["minimum_correct_pairs"],
            }
        )
    return summary


def recompute_four_choice(output, group, record):
    if record["state"] != "qualified":
        return
    question_choices = np.asarray([x["choices"] for x in group["heldout"]])
    labels = np.asarray([x["labels"][0] for x in group["heldout"]])
    ref_file = output / f"group-{group['group']:02d}-reference.npz"
    with np.load(ref_file, allow_pickle=False) as native:
        for array_name, field in (
            ("reranked_full_0", "forced_choice_full_correct"),
            ("reranked_heldout_0", "forced_choice_correct"),
            ("reranked_heldout_1", "forced_choice_correct"),
        ):
            logits = native[array_name]
            raw = np.take_along_axis(logits, question_choices, axis=1)
            prediction = question_choices[np.arange(len(labels)), raw.argmax(axis=1)]
            value = int(np.count_nonzero(prediction == labels))
            if field == "forced_choice_full_correct":
                record[field] = value
            else:
                record["arms"][int(array_name[-1])][field] = value


def summarize(groups, inference):
    count = np.asarray([[row["count"] for row in group["arms"]] for group in groups])
    hits = np.asarray([[row["agreement"] for row in group["arms"]] for group in groups])
    assert hits.shape == count.shape == (20, 2) and (count > 0).all()
    size = 12 * len(groups)
    rng = np.random.default_rng(inference["bootstrap_seed"])
    n = inference["bootstrap_draws"]
    strata_indices = [
        np.array([i for i, row in enumerate(groups) if row["stratum"] == s]) for s in ("short", "long")
    ]
    draw = np.concatenate(
        [rng.choice(inds, size=(n, len(inds)), replace=True) for inds in strata_indices], axis=1
    )
    diff = np.diff(hits[draw].sum(axis=1), axis=1)[:, 0] / size
    counts = count[draw].sum(axis=1)
    ratio = counts[:, 1] / counts[:, 0]
    lower = float(np.quantile(diff, 0.05))
    ratio_lower = float(np.quantile(ratio, 0.05))
    accuracy = [sum(group["arms"][i]["accuracy"] for group in groups) for i in (0, 1)]
    four_choice = [sum(group["arms"][i]["forced_choice_correct"] for group in groups) for i in (0, 1)]
    return {
        "heldout_prompts": size,
        "workflow_pairs": len(groups),
        "agreed_with_full_model": hits.sum(axis=0).tolist(),
        "increase_in_fidelity": float((hits[:, 1] - hits[:, 0]).sum() / size),
        "fidelity_one_sided_lower_95": lower,
        "fidelity_two_sided_interval_95": np.quantile(diff, [0.025, 0.975]).tolist(),
        "higher_fidelity_established": lower > 0,
        "qualified_masks": count.sum(axis=0).tolist(),
        "capacity_ratio": float(count[:, 1].sum() / count[:, 0].sum()),
        "capacity_one_sided_lower_95": ratio_lower,
        "capacity_two_sided_interval_95": np.quantile(ratio, [0.025, 0.975]).tolist(),
        "secondary_joint_criterion_met": bool(
            ratio_lower > 1 and hits[:, 1].sum() / size >= 0.8 and lower >= -0.1
        ),
        "same_mask": sum(row["same_selected_mask"] for row in groups),
        "mean_request_seconds": [
            float(np.mean([group["arms"][i]["seconds"] for group in groups])) for i in (0, 1)
        ],
        "task_correct": accuracy,
        "full_model_task_correct": sum(group["arms"][0]["full_correct"] for group in groups),
        "forced_choice_task_correct": four_choice,
        "forced_choice_full_model_correct": sum(group["forced_choice_full_correct"] for group in groups),
        "audit_seconds": sum(row["audit_seconds"] for row in groups),
    }


def audit(output, assignment, digest_of_plan):
    verified_inputs = validate_assignment(assignment)
    terminal_file = output / "terminal.json"
    terminal = read(terminal_file) if terminal_file.exists() else {"state": "incomplete"}
    choices_path = output / "choices.json"
    if choices_path.exists():
        assert read(choices_path) == {
            "deadline": 90,
            "search_deadline": 60,
            "density": 0.20,
            "cap": 8192,
            "profiles": [["nnsight_graph", 1], ["packed_graph", 128]],
            "inputs_sha256": digest_of_plan,
        }
    events_path = output / "events.jsonl"
    events = (
        [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
        if events_path.exists()
        else []
    )
    starts = [
        (event["phase"], event["group"], event["arm"])
        for event in events
        if event["event"] == "request_started"
    ]
    expected = [
        (phase, group["group"], arm)
        for phase, study in (("training_pilot", "pilots"), ("confirmation", "groups"))
        for group in assignment[study]
        for arm in (group["first_arm"], 1 - group["first_arm"])
    ]
    assert starts == expected[: len(starts)]
    # Original captures store the runtime receipt alongside the results directory.
    runtime_path = output / "runtime.json"
    runtime = read(runtime_path if runtime_path.exists() else output.parent / "runtime.json")
    if not choices_path.exists() and "inputs_sha256" not in runtime:
        raise ValueError("Cannot verify the assignment for this incomplete historical run.")
    if "inputs_sha256" in runtime and runtime["inputs_sha256"] != digest_of_plan:
        raise ValueError("The results belong to a different assignment.")
    assert (runtime["gpu"], runtime["torch"], runtime["nnsight"], runtime["transformers"]) == (
        "NVIDIA GeForce RTX 3090",
        "2.6.0+cu124",
        "0.5.15",
        "4.46.3",
    )
    all_groups = {}
    for part, stage in (("pilots", output / "pilot"), ("groups", output)):
        rows = []
        for group in assignment[part]:
            try:
                row = audit_group(stage, group)
                recompute_four_choice(stage, group, row)
            except FileNotFoundError:
                row = {"state": "incomplete", "group": group["group"]}
            except (OSError, AssertionError, ValueError, KeyError, IndexError) as exc:
                row = {
                    "state": "unqualified",
                    "group": group["group"],
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            row["stratum"] = group["stratum"]
            rows.append(row)
        all_groups[part] = rows
    counts = {role: dict(Counter(row["state"] for row in values)) for role, values in all_groups.items()}
    complete = terminal == {"state": "complete", "groups": 20} and counts == {
        "pilots": {"qualified": 2},
        "groups": {"qualified": 20},
    }
    if complete:
        assert choices_path.exists() and starts == expected
        ends = [
            (e["phase"], e["group"], e["arm"])
            for e in events
            if e["event"] == "request_ended" and e["saved"]
        ]
        references = [(e["phase"], e["group"]) for e in events if e["event"] == "reference_ended"]
        assert ends == expected and references == [(phase, group) for phase, group, _ in expected[::2]]
    summary = summarize(all_groups["groups"], assignment["inference"]) if complete else None
    cost = {
        f"{phase}_{kind}_seconds": sum(
            event["external_seconds"]
            for event in events
            if event["event"] == kind and event["phase"] == phase
        )
        for phase in ("training_pilot", "confirmation")
        for kind in ("request_ended", "reference_ended")
    }
    return {
        "terminal": terminal,
        "assignment_sha256": digest_of_plan,
        "runtime": runtime,
        "coverage": counts,
        "started_requests": len(starts),
        "external_phase_costs": cost,
        "inference": summary,
        "verified_inputs": verified_inputs,
        **all_groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Output from the development screen or fidelity run")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    plan = read(args.inputs)
    checksum = digest(args.inputs)
    if "rows" in plan:
        runtime = args.results / "runtime.json"
        if runtime.exists() and read(runtime)["inputs_sha256"] != checksum:
            raise ValueError("Development assignment mismatch.")
        report = audit_development(args.results, plan, checksum)
    else:
        report = audit(args.results, plan, checksum)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("groups", "pilots")}, indent=2))


if __name__ == "__main__":
    main()
