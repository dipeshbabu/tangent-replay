"""Verify both clocks, shortlist decisions, and held-out fidelity on CPU."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from analyses.phi2_budget_audit import TOLERANCE, discrepancy, read, vector_matches, verify_ordered_work
from experiments.phi2_selection_rerank_protocol import (
    BOOTSTRAP_SEED, CAP, DEADLINE, DENSITY, DISCOVERY, GROUPS_PER_TEMPLATE, HELDOUT, PROFILES,
    SEARCH_DEADLINE, SELECTION, TEMPLATES, choose, discovery_losses, shortlist, signatures,
)
from experiments.pythia_compiler_study.inputs import digest


def audit_group(path, group):
    stem = path / f"group-{group['group']:02d}"
    receipt = read(stem.with_name(f"{stem.name}-audit.json"))
    assert receipt["group"] == group["group"]
    result = {"group": group["group"], "template": group["template"], "audit_seconds": receipt["audit_seconds"],
              "arms": []}
    labels = np.asarray([row["labels"][0] for row in group["heldout"]])
    with np.load(stem.with_name(f"{stem.name}-reference.npz"), allow_pickle=False) as ref:
        maximum, canon, targets = ref["masks"], ref["canonical"], ref["targets"]
        assert maximum.shape == (len(maximum), 1056) and len(maximum) <= CAP
        assert canon.shape == (DISCOVERY, len(maximum)) and targets.shape == (DISCOVERY,)
        assert (maximum.sum(axis=1) == round(1056 * DENSITY)).all()
        assert len({np.packbits(mask).tobytes() for mask in maximum}) == len(maximum)
        selected_masks = []
        for arm in (0, 1):
            base = stem.with_name(f"{stem.name}-arm-{arm}")
            row = read(base.with_suffix(".json"))
            assert (row["group"], row["template"], row["arm"], row["deadline"]) == (
                group["group"], group["template"], arm, DEADLINE)
            search, winner = row["search"], row["reranked"]
            assert search["profile"] == PROFILES[arm]
            count = search["candidate_count"]
            valid = verify_ordered_work(search, count, deadline=SEARCH_DEADLINE)
            data = {"qualified": False, "count": count, "seconds": row["seconds"], "search_seconds": search["seconds"]}
            if winner is not None:
                valid &= search["seconds"] <= row["seconds"] <= DEADLINE and row["memory_delta"] <= 16 * 1024**2
                valid &= len(search["validation"]) == DISCOVERY and all(v["qualified"] for v in search["validation"])
                assert 0 < count <= len(maximum)
                with np.load(base.with_suffix(".npz"), allow_pickle=False) as actual:
                    assert len(actual["masks"]) == count
                    valid &= np.array_equal(actual["masks"], maximum[:count])
                    values, own_targets = actual["values"], actual["targets"]
                    loss = discovery_losses(values, own_targets)
                    reference_loss = discovery_losses(canon[:, :count], targets)
                    indices = shortlist(loss)
                    assert np.array_equal(indices, actual["shortlist"])
                    assert winner == choose(indices, loss, actual["selection_logits"], actual["selection_full"])
                    valid &= np.array_equal(np.sort(indices), np.sort(shortlist(reference_loss)))
                    valid &= np.abs(discrepancy(values, canon[:, :count])).max() <= TOLERANCE
                    valid &= np.array_equal(own_targets, targets)
                    valid &= int(reference_loss.argmin()) == search["selected"]
                    selected_masks.append(actual["masks"][winner].copy())
                    independent, clean = ref[f"selection_reference_{arm}"], ref[f"selection_full_{arm}"]
                    assert winner in indices
                    shape = (-1, clean.shape[-1])
                    valid &= vector_matches(actual["selection_logits"].reshape(shape), independent.reshape(shape))[0]
                    valid &= vector_matches(actual["selection_full"], clean)[0]
                    valid &= choose(indices, reference_loss, independent, clean) == winner
                heldout = ref[f"reranked_heldout_{arm}"]
                clean = ref[f"reranked_full_{arm}"]
                discovery_heldout = ref[f"discovery_heldout_{arm}"]
                assert len(heldout) == len(clean) == len(discovery_heldout) == HELDOUT
                valid &= vector_matches(ref[f"heldout_method_{arm}"], heldout)[0]
                valid &= vector_matches(clean, ref[f"discovery_full_{arm}"])[0]
                if arm:
                    valid &= vector_matches(clean, ref["reranked_full_0"])[0]
                full = clean.argmax(axis=-1)
                data.update(
                    qualified=bool(valid and receipt["same_prefix"]),
                    full_correct=int((full == labels).sum()),
                    agreement=int((heldout.argmax(axis=1) == full).sum()),
                    discovery_agreement=int((discovery_heldout.argmax(axis=1) == full).sum()),
                    accuracy=int((heldout.argmax(axis=1) == labels).sum()),
                    changed_by_rerank=winner != search["selected"],
                )
            assert data["qualified"] == receipt["arms"][str(arm)]["qualified"]
            result["arms"].append(data)
    result["state"] = "qualified" if all(a["qualified"] for a in result["arms"]) else "unqualified"
    result["same_selected_mask"] = len(selected_masks) == 2 and np.array_equal(*selected_masks)
    return result


def summarize(rows):
    groups = sorted({row["template"] for row in rows})
    assert len(groups) == TEMPLATES and len(rows) == TEMPLATES * GROUPS_PER_TEMPLATE
    by_template = []
    for key in groups:
        records = [row["arms"] for row in rows if row["template"] == key]
        assert len(records) == GROUPS_PER_TEMPLATE
        by_template.append([[sum(r[arm][metric] for r in records) for arm in (0, 1)] for metric in (
            "agreement", "discovery_agreement", "accuracy", "full_correct", "count", "seconds", "changed_by_rerank")])
    metrics = np.asarray(by_template)
    total = len(rows) * HELDOUT
    divisor = GROUPS_PER_TEMPLATE * HELDOUT
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(TEMPLATES, size=(50_000, TEMPLATES))
    contrast = (metrics[:, 0, 1] - metrics[:, 0, 0]) / divisor
    difference = contrast[indices].mean(axis=1)
    rerank_effect = (metrics[:, 0, :] - metrics[:, 1, :]) / divisor
    low = float(np.quantile(difference, .05))
    counts = metrics.sum(axis=0)
    return {
        "qualified_groups": len(rows), "heldout_prompts": total, "templates": TEMPLATES,
        "agreement_counts": counts[0].astype(int).tolist(), "discovery_only_agreement_counts": counts[1].astype(int).tolist(),
        "task_accuracy_counts": counts[2].astype(int).tolist(), "full_model_correct": int(counts[3, 0]),
        "qualified_mask_counts": counts[4].astype(int).tolist(), "mean_seconds": (counts[5] / len(rows)).tolist(),
        "rerank_changed_mask_groups": counts[6].astype(int).tolist(),
        "same_selected_mask_groups": sum(row["same_selected_mask"] for row in rows),
        "replay_minus_nnsight_agreement": float(contrast.mean()), "one_sided_lower_95": low,
        "two_sided_interval_95": np.quantile(difference, [.025, .975]).tolist(),
        "higher_fidelity_established": low > 0,
        "rerank_minus_discovery_agreement": rerank_effect.mean(axis=0).tolist(),
        "rerank_difference_intervals_95": np.quantile(rerank_effect[indices].mean(axis=1), [.025, .975], axis=0).T.tolist(),
        "audit_seconds": sum(row["audit_seconds"] for row in rows),
    }


def audit(output, inputs):
    plan = read(inputs)
    groups = plan["groups"]
    assert Counter(group["template"] for group in groups) == {
        template: GROUPS_PER_TEMPLATE for template in {group["template"] for group in groups}}
    assert len({group["template"] for group in groups}) == TEMPLATES
    assert {group["template"] for group in groups}.isdisjoint(plan["prior_templates"])
    for template in {group["template"] for group in groups}:
        assert sorted(group["first_arm"] for group in groups if group["template"] == template) == [0, 1]
    seen = set()
    for group in groups:
        for role, count in (("discovery", DISCOVERY), ("selection", SELECTION), ("heldout", HELDOUT)):
            assert len(group[role]) == count
            for record in group[role]:
                keys = signatures(record)
                assert len(keys) == 2 and seen.isdisjoint(keys)
                seen.update(keys)
    path = output / "terminal.json"
    state = read(path) if path.exists() else {"state": "incomplete"}
    rows = []
    if (output / "choices.json").exists():
        assert read(output / "choices.json") == {"deadline": DEADLINE, "search_deadline": SEARCH_DEADLINE,
                                                "density": DENSITY, "cap": CAP, "profiles": PROFILES,
                                                "inputs_sha256": digest(inputs)}
        for group in groups:
            try:
                rows.append(audit_group(output, group))
            except FileNotFoundError:
                rows.append({"group": group["group"], "state": "incomplete"})
            except (OSError, AssertionError, ValueError, KeyError, IndexError) as exc:
                rows.append({"group": group["group"], "state": "unqualified", "reason": f"{type(exc).__name__}: {exc}"})
    qualified = sum(row["state"] == "qualified" for row in rows)
    result = summarize(rows) if qualified == len(groups) and state == {"state": "complete", "groups": len(groups)} else None
    return {"terminal": state, "requested_groups": len(groups), "qualified_groups": qualified,
            "groups": rows, "inference": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = audit(args.results, args.inputs)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "groups"}))


if __name__ == "__main__":
    main()
