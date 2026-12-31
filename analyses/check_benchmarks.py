"""Recompute report counts and rates using only the public CSV files."""

import csv
import math
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "benchmarks"
BUDGET = {"Qwen3-1.7B-Base": 405.6112754702569, "SmolLM2-1.7B": 319.199867194891}
METHODS = {"raw", "native", "fix16", "fix32e", "fix32g", "fix64", "adaptive", "replay"}


def read_csv(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(folder=DATA):
    groups = defaultdict(list)
    for row in read_csv(folder, "report_attempts.csv"):
        groups[row["model"], row["method"]].append(row)
    expected = {(m, k) for m in BUDGET for k in METHODS}
    require(groups.keys() == expected, "Missing or unexpected method")
    summaries = read_csv(folder, "report_rates.csv")
    require(len(summaries) == len(expected), "Summary coverage")
    for s in summaries:
        key = model, method = s["model"], s["method"]
        require(key in expected, f"Unexpected or duplicate summary {key}")
        expected.remove(key)
        rows = sorted(groups[key], key=lambda r: int(r["group"]))
        require(
            [int(r["group"]) for r in rows] == list(range(1, 25)),
            f"Group coverage {key}",
        )
        require(int(s["groups"]) == len(rows), "Group denominator")
        time = production = 0.0
        matches = winners = within = 0
        for row in rows:
            charged = float(row["charged_seconds"])
            cost = float(row["production_seconds"])
            require(0 < cost <= charged and math.isfinite(charged), f"Timing {key}")
            time += charged
            production += cost
            # All released attempts passed the independent operational checks.
            gaps = [
                abs(float(row["measured_" + label]) - float(row["reference_" + label]))
                for label in ("ablation", "restoration")
            ]
            require(all(map(math.isfinite, gaps)), f"Invalid measurement {key}")
            match = max(gaps) <= 1e-4
            require(str(match) == row["matched"], f"Report mismatch {key}")
            matches += match
            within += match and time <= BUDGET[model]
            require(row["same_winner"] in {"True", "False"}, f"Winner flag {key}")
            winners += row["same_winner"] == "True"
        for label, value in (
            ("matches", matches),
            ("same_winner", winners),
            ("matches_by_budget", within),
        ):
            require(int(s[label]) == value, f"{label} mismatch {key}")
        for label, value in (
            ("matches_per_hour", 3600 * matches / time),
            ("mean_production_seconds", production / len(rows)),
            ("mean_charged_seconds", time / len(rows)),
        ):
            require(
                math.isclose(float(s[label]), value, rel_tol=1e-12),
                f"{label} mismatch {key}",
            )
    return sum(map(len, groups.values())), len(summaries)


if __name__ == "__main__":
    count, settings = check()
    print(f"Verified {count} attempts across {settings} model/method pairs.")
