"""Independently verify and summarize the Phi-2 deadline sweep on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyses.phi2_budget_audit import checked_group


DEADLINES = (30, 60, 90)
DENSITY = .20
CAP = 8192
PROFILES = [["nnsight_graph", 1], ["packed_graph", 128]]


def summarize(groups, draws):
    counts = np.asarray([[a["count"] for a in g["arms"]] for g in groups])
    fidelity = np.asarray([[a["fidelity"] for a in g["arms"]] for g in groups])
    sampled_counts = counts[draws].sum(axis=1)
    ratios = sampled_counts[:, 1] / sampled_counts[:, 0]
    differences = (fidelity[draws][:, :, 1] - fidelity[draws][:, :, 0]).mean(axis=1)
    alpha = .05 / len(DEADLINES)
    ratio_low = float(np.quantile(ratios, alpha))
    fidelity_low = float(np.quantile(differences, alpha))
    return {
        "count_totals": counts.sum(axis=0).tolist(),
        "compiled_over_nnsight": float(counts[:, 1].sum() / counts[:, 0].sum()),
        "ratio_familywise_lower": ratio_low,
        "ratio_descriptive_interval_95": np.quantile(ratios, [.025, .975]).tolist(),
        "heldout_fidelity": fidelity.mean(axis=0).tolist(),
        "fidelity_by_arm_descriptive_interval_95": np.quantile(fidelity[draws].mean(axis=1), [.025, .975], axis=0).tolist(),
        "fidelity_difference": float((fidelity[:, 1] - fidelity[:, 0]).mean()),
        "fidelity_familywise_lower": fidelity_low,
        "fidelity_descriptive_interval_95": np.quantile(differences, [.025, .975]).tolist(),
        "heldout_accuracy": np.mean([[a["accuracy"] for a in g["arms"]] for g in groups], axis=0).tolist(),
        "full_model_accuracy": float(np.mean([g["arms"][0]["full_accuracy"] for g in groups])),
        "mean_seconds": np.mean([[a["seconds"] for a in g["arms"]] for g in groups], axis=0).tolist(),
        "joint_pass": bool(ratio_low > 1 and fidelity[:, 1].mean() >= .80 and fidelity_low >= -.10),
    }


def check_common_prefixes(output, groups):
    """Check the saved reference slices and request identities across deadlines."""
    for group in groups:
        index = group["group"]
        references = []
        for deadline in DEADLINES:
            folder = output / str(deadline)
            stem = f"group-{index:02d}"
            reference = folder / f"{stem}-reference.npz"
            if reference.is_file():
                with np.load(reference) as arrays:
                    references.append((arrays["masks"], arrays["canonical"], arrays["targets"]))
            for arm in (0, 1):
                row = folder / f"{stem}-arm-{arm}.json"
                if row.is_file():
                    fields = json.loads(row.read_text())
                    assert (fields["group"], fields["arm"], fields["deadline"]) == (index, arm, deadline)
        if references:
            longest_masks, longest_values, targets = max(references, key=lambda ref: len(ref[0]))
            for masks, values, own_targets in references:
                if len(masks):
                    assert np.array_equal(masks, longest_masks[:len(masks)])
                    assert np.array_equal(values, longest_values[:, :len(masks)])
                    assert np.array_equal(own_targets, targets)


def audit(output, inputs):
    groups = json.loads(inputs.read_text())["groups"]
    assert len(groups) == len({g["template"] for g in groups}) == 9
    report = {"template_groups": len(groups), "deadlines": {}}
    terminal = output / "terminal.json"
    report["state"] = json.loads(terminal.read_text())["state"] if terminal.exists() else "incomplete"
    choices = output / "choices.json"
    if not choices.exists():
        return report
    frozen = json.loads(choices.read_text())
    assert (frozen["deadlines"], frozen["density"], frozen["cap"], frozen["profiles"]) == (
        list(DEADLINES), DENSITY, CAP, PROFILES
    )
    assert frozen["inputs_sha256"] == hashlib.sha256(inputs.read_bytes()).hexdigest()
    check_common_prefixes(output, groups)
    draws = np.random.default_rng(761118).integers(len(groups), size=(20_000, len(groups)))
    for deadline in DEADLINES:
        rows = [checked_group(output / str(deadline), group, DENSITY, PROFILES,
                              deadline=deadline, cap=CAP) for group in groups]
        found = [row for row in rows if row is not None]
        qualified = sum(all(a["qualified"] for a in row["arms"]) for row in found)
        item = {"audited_groups": len(found), "qualified_groups": qualified, "groups": found}
        if qualified == len(groups):
            item["paired"] = summarize(found, draws)
        report["deadlines"][str(deadline)] = item
    report["all_deadlines_pass"] = all(item.get("paired", {}).get("joint_pass", False)
                                       for item in report["deadlines"].values())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    data = audit(a.output, a.inputs)
    a.report.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    concise = dict(data, deadlines={d: {k: v for k, v in row.items() if k != "groups"}
                                    for d, row in data["deadlines"].items()})
    print(json.dumps(concise))


if __name__ == "__main__":
    main()
