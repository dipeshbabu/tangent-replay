"""Recheck the saved fixed-budget comparison and test fidelity superiority."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from analyses.phi2_budget_audit import checked_group, read
from experiments.phi2_fidelity_superiority_protocol import (
    CAP, DEADLINE, DENSITY, GROUPS_PER_TEMPLATE, HELDOUT, PROFILES, TEMPLATES, signatures,
)
from experiments.pythia_compiler_study.inputs import digest


def summarize(rows):
    keys = sorted({row["template"] for row in rows})
    assert len(keys) == TEMPLATES
    statistics = []
    for key in keys:
        pairs = [row["arms"] for row in rows if row["template"] == key]
        assert len(pairs) == GROUPS_PER_TEMPLATE
        statistics.append([[np.mean([pair[arm][metric] for pair in pairs]) for arm in (0, 1)]
                           for metric in ("fidelity", "accuracy", "count", "seconds", "full_accuracy")])
    stats = np.asarray(statistics)
    fidelity = stats[:, 0, :]
    differences = fidelity[:, 1] - fidelity[:, 0]
    indices = np.random.default_rng(374104).integers(len(keys), size=(50000, len(keys)))
    draws = differences[indices].mean(axis=1)
    lower = float(np.quantile(draws, .05))
    fidelity_means, accuracy, counts, seconds, full_accuracy = stats.mean(axis=0)
    return {
        "template_clusters": len(keys), "groups": len(rows), "heldout_prompts": len(rows) * HELDOUT,
        "heldout_agreement": fidelity_means.tolist(),
        "replay_minus_nnsight_agreement": float(differences.mean()),
        "one_sided_lower_95": lower,
        "two_sided_interval_95": np.quantile(draws, [.025, .975]).tolist(),
        "higher_fidelity_established": lower > 0,
        "heldout_task_accuracy": accuracy.tolist(),
        "full_model_task_accuracy": float(full_accuracy[0]),
        "qualified_counts": np.rint(counts * len(rows)).astype(int).tolist(),
        "candidate_count_ratio": float(counts[1] / counts[0]),
        "mean_request_seconds": seconds.tolist(),
        "same_selected_masks": sum(row["same_selected_mask"] for row in rows),
        "timed_seconds": float(stats[:, 3].sum() * GROUPS_PER_TEMPLATE),
        "reference_seconds": float(sum(row["audit_seconds"] for row in rows)),
        "template_effects": dict(zip(keys, differences.tolist())),
    }


def audit(root, inputs):
    assignment = read(inputs)
    groups = assignment["groups"]
    assert len(groups) == TEMPLATES * GROUPS_PER_TEMPLATE
    assert sorted(Counter(group["template"] for group in groups).values()) == [GROUPS_PER_TEMPLATE] * TEMPLATES
    assert [group["group"] for group in groups] == list(range(len(groups)))
    seen = set()
    for group in [assignment["pilot"], *groups]:
        for record in group["discovery"] + group["heldout"]:
            assert seen.isdisjoint(signatures(record))
            seen.update(signatures(record))
    status_path = root / "terminal.json"
    state = read(status_path) if status_path.exists() else {"state": "incomplete"}
    choices = root / "choices.json"
    rows = []
    if choices.exists():
        assert read(choices) == {"deadline": DEADLINE, "density": DENSITY, "cap": CAP,
                                 "profiles": PROFILES, "inputs_sha256": digest(inputs)}
        for group in groups:
            i = group["group"]
            stem = root / f"group-{i:02d}"
            try:
                row = checked_group(root, group, DENSITY, PROFILES, deadline=DEADLINE, cap=CAP)
                if row is None:
                    rows.append({"group": i, "state": "missing_reference"})
                    continue
                chosen = []
                for arm in (0, 1):
                    path = stem.with_name(f"{stem.name}-arm-{arm}")
                    spec = read(path.with_suffix(".json"))
                    assert (spec["group"], spec["arm"], spec["deadline"], spec["template"]) == (
                        i, arm, DEADLINE, group["template"])
                    if spec["selected"] is not None:
                        with np.load(path.with_suffix(".npz"), allow_pickle=False) as observation:
                            chosen.append(observation["masks"][spec["selected"]].copy())
                row["same_selected_mask"] = len(chosen) == 2 and np.array_equal(*chosen)
                row["state"] = "qualified" if all(arm["qualified"] for arm in row["arms"]) else "unqualified"
                rows.append(row)
            except (AssertionError, OSError, ValueError, KeyError, IndexError) as exc:
                rows.append({"group": i, "state": "unqualified", "reason": f"{type(exc).__name__}: {exc}"})
    qualified = sum(row["state"] == "qualified" for row in rows)
    report = {"terminal": state, "groups": rows, "qualified_groups": qualified, "requested_groups": len(groups)}
    report["inference"] = (summarize(rows) if qualified == len(groups)
                           and state == {"state": "complete", "groups": len(groups)} else None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = audit(args.results, args.inputs)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "groups"}))


if __name__ == "__main__":
    main()
