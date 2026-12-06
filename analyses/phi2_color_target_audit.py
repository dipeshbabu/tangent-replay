"""Recompute Phi-2 color-study qualification and paired outcomes on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.phi2_color_target_protocol import (
    CHUNK, DEADLINE, GROUP_COUNTS, MARGIN, PROMPTS, RESERVE, ROUNDS, TARGET,
    audit_predictions, initial_bank, neighborhood, threshold, validation_round,
)
from experiments.pythia_compiler_study.inputs import seed_for

TOLERANCE = 0.0001
RESTORE_BYTES = 16 * 1024 ** 2


def read_json(path):
    return json.loads(path.read_bytes())


def close_logits(actual, expected, *, full=False):
    if actual.shape != expected.shape or actual.size == 0:
        return False
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return False
    delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    if delta.max() > TOLERANCE:
        return False
    if not full:
        return True
    return bool(
        np.array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
        and (delta.max(axis=1) / np.maximum(1, np.abs(expected).max(axis=1))).max() <= TOLERANCE
        and (np.linalg.norm(delta, axis=1) /
             np.maximum(1, np.linalg.norm(expected.astype(np.float64), axis=1))).max() <= TOLERANCE
    )


def audit_arm(run, raw, saved, arm, group, seed):
    seconds = run["seconds"]
    basic = {"recorded_seconds": seconds, "memory_delta": run["memory_delta"], "stop": run["stop"],
             "candidate_count": len(raw["masks"]), "qualified": False}
    if run["winner"] is None or run["stop"] == "nonfinite":
        return basic
    count = len(raw["masks"])
    canonical = saved[f"canonical_{arm}"] if f"canonical_{arm}" in saved.files else saved["canonical"][:, :count]
    targets = saved[f"targets_{arm}"] if f"targets_{arm}" in saved.files else saved["targets"]
    valid = close_logits(raw["values"], canonical) and np.array_equal(raw["targets"], targets)
    expected = initial_bank(raw["ranks"], seed)
    seen = {np.packbits(mask).tobytes() for mask in expected}
    pos, previous_end, last_winner, reached = 0, 0, None, False
    durations = []
    for index, row in enumerate(run["rounds"], 1):
        elapsed, completed = row["start_seconds"], row["end_seconds"]
        estimated = max(durations[1:] or durations or [8.0])
        valid &= bool(
            not reached and row["round"] == index and index <= ROUNDS
            and previous_end <= elapsed <= completed <= seconds
            and abs(row["admission_estimate"] - estimated) < 1e-9
            and elapsed + RESERVE + 1.35 * estimated <= DEADLINE
        )
        end = row["count"]
        valid &= bool(0 < end - pos <= CHUNK and end <= count)
        if not (0 < end <= count):
            return basic
        if index > 1:
            expected = neighborhood(raw["masks"][last_winner], index, seed, seen)
        valid &= np.array_equal(raw["masks"][pos:end], expected)
        loss = np.sum(np.square(canonical[:, :end].astype(np.float64) - targets[:, None]), axis=0)
        last_winner = int(np.argmin(loss))
        valid &= row["winner"] == last_winner
        if validation_round(index):
            keys = [f"validation_{row['winner']}_{kind}" for kind in ("circuit", "full")]
            circuit, full = (raw[key] for key in keys)
            metric = audit_predictions(circuit, full, [p["labels"][0] for p in group["validation"]])
            valid &= metric == row.get("validation")
            reached = metric["agreement"] >= threshold(PROMPTS["validation"])
        else:
            valid &= "validation" not in row
        pos, previous_end = end, completed
        durations.append(completed - elapsed)
    valid &= bool(
        pos == count and last_winner == run["winner"]
        and reached == (run["stop"] == "validation_reached")
        and seconds <= DEADLINE and run["memory_delta"] <= RESTORE_BYTES
    )
    test_logits = saved[f"test_{arm}_circuit"]
    test = audit_predictions(test_logits, saved[f"test_{arm}_full"], [p["labels"][0] for p in group["test"]])
    valid &= close_logits(saved[f"test_{arm}_actual"], test_logits, full=True)
    hit = bool(valid and reached and test["agreement"] >= threshold(PROMPTS["test"]))
    basic.update(test=test, qualified=bool(valid), validation_target_reached=reached, target_confirmed=hit,
                 restricted_seconds=seconds if hit else DEADLINE)
    return basic


def audit_group(root, phase, group):
    directory = root / f"{phase}-{group['group']:02d}"
    all_files = ["reference.npz", "reference.json"]
    all_files.extend(f"arm-{arm}.{suffix}" for arm in (0, 1) for suffix in ("json", "npz"))
    if not all((directory / name).is_file() for name in all_files):
        return {"state": "incomplete",
                "available": [name for name in all_files if (directory / name).is_file()]}
    reference = read_json(directory / "reference.json")
    seed = seed_for("phi-color-target-v1", phase, group["group"])
    with (np.load(directory / "arm-0.npz", allow_pickle=False) as native,
          np.load(directory / "arm-1.npz", allow_pickle=False) as replay,
          np.load(directory / "reference.npz", allow_pickle=False) as saved):
        common = min(len(native["masks"]), len(replay["masks"]))
        matching = np.array_equal(native["masks"][:common], replay["masks"][:common])
        matching &= np.array_equal(native["ranks"], replay["ranks"])
        result = {}
        for arm, raw in enumerate((native, replay)):
            run = read_json(directory / f"arm-{arm}.json")
            result[str(arm)] = audit_arm(run, raw, saved, arm, group, seed)
            matching &= run["arm"] == arm and result[str(arm)]["qualified"]
        matching &= reference["seed"] == seed and reference["same_common_prefix"]
        matching &= all(row["qualified"] for row in reference["arms"].values())
    return {"state": "qualified" if matching else "unqualified", "arms": result,
            "audit_seconds": reference["audit_seconds"]}


def aggregate(pairs):
    if not all(pair["state"] == "qualified" for pair in pairs) or len(pairs) != GROUP_COUNTS["confirmation"]:
        return None
    rows = [[pair["arms"][arm] for arm in ("0", "1")] for pair in pairs]
    times = np.asarray([[row["restricted_seconds"] for row in pair] for pair in rows])
    hits = np.asarray([[row["target_confirmed"] for row in pair] for pair in rows], dtype=np.float64)
    rng = np.random.default_rng(75869)
    indices = rng.integers(len(rows), size=(20000, len(rows)))
    paired_savings = times[:, 0] - times[:, 1]
    hit_difference = hits[:, 1] - hits[:, 0]
    time_lower = float(np.quantile(paired_savings[indices].mean(axis=1), 0.05))
    hit_lower = float(np.quantile(hit_difference[indices].mean(axis=1), 0.05))
    return {
        "restricted_mean_seconds": times.mean(axis=0).tolist(),
        "mean_savings_seconds": float(paired_savings.mean()),
        "savings_lower_95": time_lower,
        "confirmed_targets": hits.sum(axis=0).astype(int).tolist(),
        "target_rate_difference_lower_95": hit_lower,
        "mean_test_agreement": np.mean([[row["test"]["agreement"] / row["test"]["n"] for row in pair]
                                        for pair in rows], axis=0).tolist(),
        "mean_test_accuracy": np.mean([[row["test"]["accuracy"] / row["test"]["n"] for row in pair]
                                       for pair in rows], axis=0).tolist(),
        "joint_pass": bool(time_lower > 0 and hit_lower >= -MARGIN and hits[:, 1].mean() >= TARGET),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    assignment = read_json(args.inputs)["groups"]
    report = {phase: [audit_group(args.results, phase, group) for group in rows]
              for phase, rows in assignment.items()}
    report["terminal"] = read_json(args.results / "terminal.json") if (args.results / "terminal.json").exists() else None
    gate_passed = all(pair["state"] == "qualified" for pair in report["development"])
    if gate_passed:
        correct = sum(pair["arms"]["0"]["test"]["full_accuracy"] for pair in report["development"])
        gate_passed = correct >= threshold(GROUP_COUNTS["development"] * PROMPTS["test"])
    report["development_gate_recomputed"] = gate_passed
    report["inference"] = (aggregate(report["confirmation"])
                           if gate_passed and report["terminal"] == {"state": "complete"} else None)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
