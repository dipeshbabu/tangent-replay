"""Independently check the saved scores and summarize qualified paired requests."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(pilot, inputs):
    design = read(inputs / "design.json")
    assert read(pilot / "design.json") == design
    expected = {
        "exposed_inputs_development_diagnostic": (512, 2),
        "synthetic_operating_range_diagnostic": (64, 1),
    }
    assert (design["candidate_count"], design["repetitions"]) == expected[design["scope"]]
    assert len(design["prompts"]) == 8
    assert hashlib.sha256((inputs / "inputs.npz").read_bytes()).hexdigest() == design["arrays_sha256"]
    device = read(pilot / "device.json")
    assert device["gpu"] == "NVIDIA GeForce RTX 3090"
    assert device["model_revision"] == design["model_revision"]
    assert device["source_commit"] == design["source_commit"]
    assert device["torch"] == "2.6.0+cu124"
    warmup = read(pilot / "preflight.json")
    assert [r["profile"] for r in warmup] == [0, 1, 2, 3]
    assert all(
        r["qualified"] and r["max_absolute_error"] <= 1e-4 and r["restoration_delta_bytes"] <= 16 * 1024**2
        for r in warmup
    )
    rows = []
    cases = len(design["prompts"])
    reps = design["repetitions"]
    with np.load(inputs / "inputs.npz", allow_pickle=False) as frozen:
        for k, record in enumerate(design["prompts"]):
            native = frozen[f"canonical_{record['group']}"][record["prompt_index"]].astype(np.float64)
            for j in range(reps):
                for m in range(4):
                    stem = pilot / f"case{k:02d}-repeat{j}-mode{m}"
                    stat = read(stem.with_suffix(".json"))
                    assert (stat["case"], stat["rep"], stat["profile"]) == (k, j, m)
                    assert (stat["prefix"], stat["packing"]) == (m >= 2, m % 2 == 1)
                    assert np.isfinite(stat["seconds"]) and stat["seconds"] > 0
                    saved = np.load(stem.with_suffix(".npy"), allow_pickle=False).astype(np.float64)
                    assert saved.shape == native.shape == (design["candidate_count"],)
                    error = float(np.max(np.abs(saved - native)))
                    qualified = (
                        np.isfinite(error)
                        and error <= 1e-4
                        and stat["restoration_delta_bytes"] <= 16 * 1024**2
                    )
                    assert bool(qualified) == stat["qualified"]
                    assert stat["max_absolute_error"] == error or (
                        not np.isfinite(error) and stat["max_absolute_error"] is None
                    )
                    rows.append(stat)
    assert len(rows) == cases * reps * 4
    closure = read(pilot / "closure.json")
    assert closure["requests"] == len(rows)
    assert closure["all_qualified"] == all(row["qualified"] for row in rows)
    result = {
        "requests_audited": len(rows),
        "all_qualified": closure["all_qualified"],
        "device": device,
        "worst_absolute_error": max(
            (row["max_absolute_error"] for row in rows if row["max_absolute_error"] is not None),
            default=None,
        ),
    }
    if result["all_qualified"]:
        by_mode = [[r for r in rows if r["profile"] == profile] for profile in range(4)]
        result["profiles"] = [
            {
                "prefix": mode[0]["prefix"],
                "packing": mode[0]["packing"],
                "mean_seconds": statistics.mean(r["seconds"] for r in mode),
                "mean_physical_mlp_rows": statistics.mean(
                    r["counters"]["physical_mlp_token_rows"] for r in mode
                ),
                "mean_logical_mlp_rows": statistics.mean(
                    r["counters"]["required_mlp_token_rows"] for r in mode
                ),
            }
            for mode in by_mode
        ]
        cases_summary = []
        for case, prompt in enumerate(design["prompts"]):
            averages = [
                statistics.mean(row["seconds"] for row in mode if row["case"] == case) for mode in by_mode
            ]
            cases_summary.append(
                {
                    "group": prompt["group"],
                    "prompt_index": prompt["prompt_index"],
                    "tokens": prompt["sequence_length"],
                    "first_difference": prompt["first_difference"],
                    "prefix_off_on_ratio_unpacked": averages[0] / averages[2],
                    "prefix_off_on_ratio_packed": averages[1] / averages[3],
                    "packing_off_on_ratio_without_prefix": averages[0] / averages[1],
                    "packing_off_on_ratio_with_prefix": averages[2] / averages[3],
                }
            )
        result["paired_prompt_diagnostics"] = cases_summary
        for key in ("prefix_off_on_ratio_packed", "packing_off_on_ratio_with_prefix"):
            result[f"median_{key}"] = statistics.median(row[key] for row in cases_summary)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    result = audit(args.results, args.bundle)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "paired_prompt_diagnostics"}, indent=2
        )
    )
