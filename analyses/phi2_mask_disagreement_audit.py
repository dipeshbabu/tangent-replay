"""Recompute discovery loss and held-out agreement for the selected Phi-2 masks."""

import argparse
import json
from pathlib import Path

import numpy as np


def report(root):
    frozen = json.loads((root / "audit.json").read_bytes())
    assignment = json.loads((root / "inputs.json").read_bytes())["groups"]
    if frozen["qualified_groups"] != len(assignment) or not frozen["inference"]:
        raise ValueError("The diagnostic requires the complete qualified comparison.")
    differing = []
    all_net_matches = 0
    for group in assignment:
        stem = root / "retrieved" / "results" / f"group-{group['group']:02d}"
        arms = [json.loads(stem.with_name(f"{stem.name}-arm-{arm}.json").read_bytes()) for arm in (0, 1)]
        first, second = [arm["selected"] for arm in arms]
        with np.load(stem.with_name(f"{stem.name}-reference.npz"), allow_pickle=False) as reference:
            values, targets = reference["canonical"].astype(np.float64), reference["targets"]
            loss = np.square(values - targets[:, None]).mean(axis=0)
            assert [int(loss[:arm["candidate_count"]].argmin()) for arm in arms] == [first, second]
            full = reference["heldout_full_0"].argmax(axis=1)
            assert np.array_equal(full, reference["heldout_full_1"].argmax(axis=1))
            predictions = [reference[f"heldout_reference_{arm}"].argmax(axis=1) for arm in (0, 1)]
            matches = [int(np.count_nonzero(prediction == full)) for prediction in predictions]
            all_net_matches += matches[1] - matches[0]
            if np.array_equal(reference["masks"][first], reference["masks"][second]):
                assert np.array_equal(*predictions)
                continue
            differing.append({
                "group": group["group"], "template": group["template"], "heldout_prompts": len(full),
                "selected_indices": [first, second], "candidate_counts": [arm["candidate_count"] for arm in arms],
                "discovery_losses": [float(loss[first]), float(loss[second])],
                "replay_minus_nnsight_discovery_loss": float(loss[second] - loss[first]),
                "heldout_matches": matches, "replay_minus_nnsight_heldout_matches": matches[1] - matches[0],
            })
    assert len(differing) == len(assignment) - frozen["inference"]["same_selected_masks"] == 9
    assert sum(row["replay_minus_nnsight_heldout_matches"] for row in differing) == all_net_matches
    gain = [row["replay_minus_nnsight_heldout_matches"] for row in differing]
    return {
        "analysis": "Descriptive, conditional on differing selected masks. Method order: NNsight, Replay.",
        "different_masks": len(differing),
        "replay_lower_discovery_loss": sum(row["replay_minus_nnsight_discovery_loss"] < 0 for row in differing),
        "heldout_improved_tied_worsened": [sum(x > 0 for x in gain), sum(x == 0 for x in gain),
                                           sum(x < 0 for x in gain)],
        "heldout_matches": [sum(row["heldout_matches"][arm] for row in differing) for arm in (0, 1)],
        "heldout_prompts": sum(row["heldout_prompts"] for row in differing),
        "groups": differing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    finding = report(args.study)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(finding, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(finding))


if __name__ == "__main__":
    main()
