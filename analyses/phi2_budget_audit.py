"""Recompute Phi-2 fixed-budget claims from the saved evidence on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TOLERANCE = 1e-4


def read(path):
    return json.loads(path.read_text())


def optimum(values, targets):
    return int(np.argmin(np.square(values.astype(np.float64) - targets[:, None]).mean(axis=0)))


def discrepancy(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Invalid shape or nonfinite saved result.")
    return actual.astype(np.float64) - expected


def vector_matches(actual, expected):
    delta = discrepancy(actual, expected)
    absolute = float(np.abs(delta).max())
    infinity = np.abs(delta).max(axis=-1) / np.maximum(1, np.abs(expected).max(axis=-1))
    l2 = np.linalg.norm(delta, axis=-1) / np.maximum(1, np.linalg.norm(expected, axis=-1))
    same = np.array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))
    return absolute <= TOLERANCE and max(infinity.max(), l2.max()) <= TOLERANCE and same, absolute


def verify_ordered_work(row, count, *, deadline=60.0):
    elapsed_end, estimate = 0.0, 8.0
    assert [chunk["prefix"] for chunk in row["chunks"]] == list(range(128, count + 1, 128))
    for index, chunk in enumerate(row["chunks"]):
        assert chunk["started"] >= elapsed_end
        assert chunk["started"] + 8.0 + 1.35 * estimate <= deadline
        assert chunk["seconds"] > 0
        elapsed_end = chunk["started"] + chunk["seconds"]
        estimate = max(c["seconds"] for c in (row["chunks"][1:index + 1] or row["chunks"][:1]))
    assert row["seconds"] >= elapsed_end
    return 0 < row["seconds"] <= deadline and row["memory_delta"] <= 16 * 1024**2


def checked_group(output, group, density, profiles, *, deadline=60.0, cap=4096):
    stem = output / f"group-{group['group']:02d}"
    verdict_file = stem.with_name(stem.name + "-audit.json")
    if not verdict_file.is_file():
        return None
    verdict = read(verdict_file)
    stats = {"template": group["template"], "group": group["group"],
             "audit_seconds": verdict["audit_seconds"], "arms": []}
    with np.load(stem.with_name(stem.name + "-reference.npz")) as reference:
        masks, targets, canonical = reference["masks"], reference["targets"], reference["canonical"]
        assert 0 <= len(masks) <= cap and masks.shape[1] == 1056
        assert (masks.sum(axis=1) == round(1056 * density)).all()
        assert len({np.packbits(mask).tobytes() for mask in masks}) == len(masks)
        assert canonical.shape == (2, len(masks)) and targets.shape == (2,)
        if "heldout_full_0" in reference and "heldout_full_1" in reference:
            matched, _ = vector_matches(reference["heldout_full_0"], reference["heldout_full_1"])
            assert matched
        for arm in (0, 1):
            prefix = stem.with_name(stem.name + f"-arm-{arm}")
            row = read(prefix.with_suffix(".json"))
            assert row["profile"] == profiles[arm]
            count = row["candidate_count"]
            saved = np.load(prefix.with_suffix(".npz"))
            with saved:
                valid = verify_ordered_work(row, count, deadline=deadline)
                same_prefix = np.array_equal(saved["masks"], masks[:count])
                item = {"count": count, "seconds": row["seconds"], "qualified": False}
                if count:
                    assert 0 < count <= len(masks)
                    delta = discrepancy(saved["values"], canonical[:, :count])
                    choice = optimum(saved["values"], saved["targets"])
                    selected = optimum(canonical[:, :count], targets)
                    assert row["selected"] == choice
                    actual = reference[f"heldout_method_{arm}"]
                    expected = reference[f"heldout_reference_{arm}"]
                    full = reference[f"heldout_full_{arm}"]
                    checked, heldout_max = vector_matches(actual, expected)
                    assert actual.shape == full.shape and len(actual) == len(group["heldout"])
                    predicted = actual.argmax(axis=-1)
                    full_predicted = full.argmax(axis=-1)
                    labels = np.asarray([r["labels"][0] for r in group["heldout"]])
                    qualified = bool(valid and same_prefix and checked and np.array_equal(saved["targets"], targets)
                                     and np.abs(delta).max() <= TOLERANCE and choice == selected
                                     and len(row["validation"]) == 2 and all(c["qualified"] for c in row["validation"]))
                    item.update(qualified=qualified, fidelity=float((predicted == full_predicted).mean()),
                                accuracy=float((predicted == labels).mean()),
                                full_accuracy=float((full_predicted == labels).mean()),
                                discovery_max=float(np.abs(delta).max()), heldout_max=heldout_max)
                assert item["qualified"] == verdict["arms"][str(arm)]["qualified"]
            stats["arms"].append(item)
    return stats


def verify_development(output, groups, choice):
    rows = read(output / "density_development.json")
    density_counts = {}
    for density in (0.20, 0.35, 0.50):
        observed = []
        for group in groups:
            stamp = group["group"]
            row, = [row for row in rows if row["density"] == density and row["group"] == stamp]
            with np.load(output / f"dev-{stamp}-{density:.2f}.npz") as saved:
                assert optimum(saved["discovery"], saved["targets"]) == row["selected"]
                correct = int((saved["full"].argmax(axis=-1) == saved["selected"].argmax(axis=-1)).sum())
                assert correct == row["agreed"] and len(saved["full"]) == row["heldout"]
                observed.append((correct, row["heldout"]))
        density_counts[density] = sum(a for a, _ in observed) / sum(b for _, b in observed)
    assert density_counts == {float(k): v for k, v in choice["development_fidelity"].items()}
    passing = [d for d in density_counts if density_counts[d] >= 0.80]
    expected = min(passing) if passing else max(density_counts, key=lambda d: (density_counts[d], -d))
    assert expected == choice["density"] and bool(passing) == choice["development_floor_met"]


def summarize(groups):
    keys = sorted({g["template"] for g in groups})
    assert len(keys) == 9
    counts, fidelities = [], []
    for key in keys:
        pair = [g["arms"] for g in groups if g["template"] == key]
        assert len(pair) == 2
        counts.append([sum(row[i]["count"] for row in pair) for i in (0, 1)])
        fidelities.append([np.mean([row[i]["fidelity"] for row in pair]) for i in (0, 1)])
    counts, fidelity = np.asarray(counts), np.asarray(fidelities)
    draws = np.random.default_rng(761118).integers(len(keys), size=(20_000, len(keys)))
    draw_counts = counts[draws].sum(axis=1)
    draws_ratio = draw_counts[:, 1] / draw_counts[:, 0]
    differences = (fidelity[draws][:, :, 1] - fidelity[draws][:, :, 0]).mean(axis=1)
    ratio_low = float(np.quantile(draws_ratio, .05))
    difference_low = float(np.quantile(differences, .05))
    joint = ratio_low > 1 and fidelity[:, 1].mean() >= .8 and difference_low >= -.10
    return {
        "template_clusters": len(keys), "paired_groups": len(groups),
        "qualified_counts": counts.sum(axis=0).tolist(),
        "count_ratio": float(counts[:, 1].sum() / counts[:, 0].sum()), "count_ratio_lower_95": ratio_low,
        "count_ratio_interval_95": np.quantile(draws_ratio, [.025, .975]).tolist(),
        "fidelity": fidelity.mean(axis=0).tolist(),
        "fidelity_difference": float((fidelity[:, 1] - fidelity[:, 0]).mean()),
        "fidelity_difference_lower_95": difference_low,
        "fidelity_difference_interval_95": np.quantile(differences, [.025, .975]).tolist(),
        "heldout_accuracy": [float(np.mean([g["arms"][i]["accuracy"] for g in groups])) for i in (0, 1)],
        "full_accuracy": float(np.mean([g["arms"][0]["full_accuracy"] for g in groups])),
        "mean_seconds": [float(np.mean([g["arms"][i]["seconds"] for g in groups])) for i in (0, 1)],
        "joint_criterion_met": bool(joint),
    }


def audit(output, inputs):
    assigned = read(inputs)["groups"]
    report = {"requested_groups": len(assigned["confirmation"]), "groups": []}
    if not (output / "choices.json").is_file():
        return dict(report, state="development_incomplete")
    choice = read(output / "choices.json")
    assert choice["inputs_sha256"] == hashlib.sha256(inputs.read_bytes()).hexdigest()
    verify_development(output, assigned["development"], choice)
    assert choice["profiles"] == [["nnsight_graph", 1], ["packed_graph", 128]]
    for group in assigned["confirmation"]:
        item = checked_group(output, group, choice["density"], choice["profiles"])
        if item is not None:
            report["groups"].append(item)
    report.update(choices=choice, qualified_groups=sum(all(c["qualified"] for c in g["arms"]) for g in report["groups"]))
    report["state"] = read(output / "terminal.json")["state"] if (output / "terminal.json").exists() else "incomplete"
    if report["qualified_groups"] == report["requested_groups"] and report["state"] == "complete":
        report["paired_inference"] = summarize(report["groups"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = audit(args.output, args.inputs)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "groups"}))


if __name__ == "__main__":
    main()
