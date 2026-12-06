"""Audit saved Phi-2 workflow vectors without a GPU or model weights."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.pythia_compiler_study.statistics import paired_interval


def load(path):
    return json.loads(path.read_text())


def selection(values, targets):
    return int(np.argmin(((values.astype(np.float64) - targets[:, None]) ** 2).mean(axis=0)))


def check(actual, expected):
    if actual.shape != expected.shape or not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return float("inf")
    delta = actual.astype(np.float64) - expected
    return float(np.abs(delta).max())


def audit(directory, inputs, registration):
    assignment = load(inputs)
    plan = load(registration)
    tolerance = plan["absolute_tolerance"]
    allowance = plan["temporary_restoration_allowance"]
    repetitions = plan.get("timing_repetitions", 2)
    isolated_bank = plan.get("isolated_bank", True)
    choices = directory / "choices.json"
    result = {"model": plan["model"], "tolerance": tolerance, "expected_groups": 16, "cases": {}}
    if not choices.exists():
        result.update(state="no_frozen_confirmation", development_rows=len(
            load(directory / "development.json") if (directory / "development.json").exists() else []))
        return result
    chosen = load(choices)
    result["choices"] = chosen
    assert chosen["inputs_sha256"] == sha256(inputs.read_bytes()).hexdigest()
    assert chosen["driver_sha256"] == plan["source_sha256"]["experiments/phi_compiler_study.py"]
    if isolated_bank:
        development = load(directory / "development.json")
    else:
        assert chosen["nnsight"] == assignment["development_choices"]["nnsight"]
        assert chosen["compiled"] == assignment["development_choices"]["compiled"]
        qualification = load(directory / "boundary_qualification.json")
        assert len(qualification) == 4 and all(row["qualified"] for row in qualification)
        assert all(row["memory_delta"] <= allowance and
                   all(check["qualified"] for check in row["selected_checks"]) for row in qualification)
        development = []
    eligible = {}
    for profile in dict.fromkeys(tuple(row["profile"]) for row in development):
        rows = [row for row in development if tuple(row["profile"]) == profile]
        if len(rows) == 4 and all(row["qualified"] for row in rows):
            eligible[profile] = sum(row["seconds"] for row in rows) / len(rows)
    if isolated_bank:
        assert tuple(chosen["nnsight"]) == min((p for p in eligible if p[0].startswith("nnsight")), key=eligible.get)
        assert tuple(chosen["compiled"]) == min((p for p in eligible if p[0].startswith("packed")), key=eligible.get)
    for task, stages in assignment["tasks"].items():
        groups, missing, failures = [], [], []
        for group in stages["confirmation"]:
            index = group["group"]
            prefix = f"{task}-{index}"
            reference = directory / (prefix + "-reference.npz")
            if not reference.exists():
                missing.append(index)
                continue
            with np.load(reference) as ref:
                masks, canonical, targets = ref["masks"], ref["canonical"], ref["targets"]
            assert len(masks) == 1024 and masks.shape[1] == 1056
            assert (masks.sum(axis=1) == 106).all()
            assert len({np.packbits(mask).tobytes() for mask in masks}) == len(masks)
            assert canonical.shape == (2, 1024) and targets.shape == (2,)
            winner = selection(canonical, targets)
            cells = []
            for arm, method in enumerate(("nnsight", "compiled")):
                for repetition in range(repetitions):
                    stem = directory / f"{prefix}-{repetition}-{arm}"
                    if not stem.with_suffix(".json").exists() or not stem.with_suffix(".npz").exists():
                        continue
                    row = load(stem.with_suffix(".json"))
                    with np.load(stem.with_suffix(".npz")) as observed:
                        assert np.array_equal(observed["masks"], masks)
                        assert np.array_equal(observed["targets"], targets)
                        assert row["profile"] == chosen[method]
                        error = check(observed["discovery"], canonical)
                        if isolated_bank:
                            error = max(error, check(observed["primary_bank"], canonical[0]))
                        selected = selection(observed["discovery"], targets)
                        assert selected == row["selected"] and winner == row["canonical_selection"]
                        heldout, heldout_errors, correct, full_correct = [], [], 0, 0
                        for k, record in enumerate(group["heldout"], start=2):
                            actual = observed[f"heldout_{k}_actual"]
                            expected = observed[f"heldout_{k}_reference"]
                            full = observed[f"heldout_{k}_full"]
                            deviation = actual.astype(np.float64) - expected
                            scaled = max(np.abs(deviation).max() / max(1, np.abs(expected).max()),
                                         np.linalg.norm(deviation) / max(1, np.linalg.norm(expected)))
                            heldout_error = check(actual, expected)
                            heldout_errors.append(heldout_error)
                            heldout.append(bool(heldout_error <= tolerance and scaled <= tolerance
                                                and actual.argmax() == expected.argmax()))
                            correct += int(actual.argmax() == record["labels"][0])
                            full_correct += int(full.argmax() == record["labels"][0])
                    metrics = ("seconds", "bank_seconds") if isolated_bank else ("seconds",)
                    restoration = row["memory_delta"]
                    if isolated_bank:
                        restoration = max(restoration, row["bank_memory_delta"])
                    credible = (error <= tolerance and selected == winner and all(heldout) and
                                restoration <= allowance and all(0 < row[key] < 4800 for key in metrics))
                    absolute = error if np.isfinite(error) else None
                    if not credible or not row["qualified"]:
                        failures.append({"group": index, "repetition": repetition, "method": method,
                                         "absolute": absolute, "selected": selected, "expected": winner})
                    heldout_max = max(heldout_errors)
                    cells.append({"method": method, "seconds": row["seconds"], "bank_seconds": row["bank_seconds"],
                                  "absolute": absolute, "correct": correct, "full_correct": full_correct,
                                  "heldout_max_absolute": heldout_max if np.isfinite(heldout_max) else None,
                                  "qualified": credible and row["qualified"]})
            if len(cells) < 2 * repetitions:
                missing.append(index)
            groups.append({"group": index, "cells": cells})
        task_result = {"groups": groups, "missing_groups": missing, "failures": failures,
                       "timing_eligible": len(groups) == 8 and not missing and not failures}
        if task_result["timing_eligible"]:
            for group in groups:
                assert len({cell["correct"] for cell in group["cells"]}) == 1
                assert len({cell["full_correct"] for cell in group["cells"]}) == 1
            for metric in (("seconds", "bank_seconds") if isolated_bank else ("seconds",)):
                means = [[float(np.mean([c[metric] for c in g["cells"] if c["method"] == arm])) for g in groups]
                         for arm in ("nnsight", "compiled")]
                task_result[metric] = paired_interval(*means, confidence=.95)
            task_result["heldout"] = {
                "compiled": sum(g["cells"][repetitions]["correct"] for g in groups),
                "nnsight": sum(g["cells"][0]["correct"] for g in groups),
                "full": sum(g["cells"][0]["full_correct"] for g in groups),
                "prompts": 16,
            }
            task_result["diagnostics"] = {
                "discovery_comparisons": len(groups) * 2 * repetitions * 2 * 1024,
                "max_discovery_absolute_error": max(c["absolute"] for g in groups for c in g["cells"]),
                "max_heldout_absolute_error": max(c["heldout_max_absolute"] for g in groups for c in g["cells"]),
            }
        result["cases"][task] = task_result
    result["state"] = "complete" if (directory / "terminal.json").exists() else "incomplete"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    outcome = audit(args.directory, args.inputs, args.registration)
    args.output.write_text(json.dumps(outcome, indent=2, sort_keys=True) + "\n")
    print(outcome["state"])
    for task, summary in outcome["cases"].items():
        print(task, {k: v for k, v in summary.items() if k != "groups"})


if __name__ == "__main__":
    main()
