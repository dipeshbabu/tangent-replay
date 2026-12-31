"""One-shot policy for the single-prompt FP32 scaling experiment."""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GIB = 2**30
# Fresh lengths, densities and overlap. No outcome from these banks enters the fit.
LENGTHS = (48, 96, 192, 256, 384, 512, 768, 1024)
CONDITIONS = ((0.08, 0.75), (0.2, 0.25), (0.72, 0.0))


def features(t, d, p):
    return [math.log(t / 128), d, p, d * p, math.log(t / 128) * d]


def decide(model, shape, free_bytes, cur_reserved, base):
    """The budget covers the allocator, including resident weights and a 2 GiB buffer."""
    t, n, d, p = shape
    if n != 64 or t not in LENGTHS or (d, p) not in CONDITIONS:
        raise ValueError("shape outside frozen domain")
    row = base[model]
    available = min(22 * GIB, free_bytes + cur_reserved - 2 * GIB)
    safe = {}
    estimates = {}
    for name in ("native", "replay"):
        envelope = next((v for length, v in row["upper"][name] if length >= t), None)
        estimates[name] = envelope
        safe[name] = envelope is not None and available >= envelope
    prediction = sum(
        a * b for a, b in zip([1] + features(t, d, p), row["coef"], strict=True)
    )
    if not safe["native"]:
        pick = "abstain"
    elif safe["replay"] and prediction > math.log(1.05):
        pick = "replay"
    else:
        pick = "native"
    return {
        "route": pick,
        "estimate": estimates,
        "available": available,
        "admitted": safe,
        "predicted_ratio": math.exp(prediction),
    }


def fit():
    from retrospective import OUT, PRIOR, ROOT, check, digest, load

    src = PRIOR / "rows.json"
    import csv

    grid = ROOT / "data/benchmarks/scheduling_grid.csv"
    grids = {}
    with grid.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            entries = grids.setdefault("scale-" + row["model"] + "-float32", {})
            entries[str(len(entries))] = {
                "shape": [
                    int(row["tokens"]),
                    int(row["masks"]),
                    float(row["retention"]),
                    float(row["shared_prefix"]),
                ],
                "ratio": float(row["native_over_replay"])
                if row["native_over_replay"]
                else None,
            }
    records = load(src)
    base = {}
    audit = {}
    for run, cells in grids.items():
        model = run[len("scale-") : -len("-float32")]
        subset = {(r["case"], r["method"]): r for r in records if r["run"] == run}
        upper = {}
        for name in ["native", "replay"]:
            bounds = []
            worst = 0
            for t in (32, 64, 128, 256, 512, 1024):
                v = [
                    subset[f"grid-{int(idx):02}", name]
                    for idx, c in cells.items()
                    if c["shape"][:2] == [t, 64]
                ]
                check(v, "no observations")
                if not all(r["qualified"] for r in v):
                    break
                worst = max(worst, max(r["peak_reserved"] for r in v))
                bounds.append([t, math.ceil(1.10 * worst)])
            upper[name] = bounds
        design = []
        truth = []
        for idx, c in cells.items():
            t, n, d, p = c["shape"]
            if n != 64 or c["ratio"] is None:
                continue
            a, b = [
                subset[f"grid-{int(idx):02}", name] for name in ["native", "replay"]
            ]
            check(
                a["qualified"]
                and b["qualified"]
                and math.isclose(a["seconds"] / b["seconds"], c["ratio"]),
                "stale ratio",
            )
            design.append([1] + features(t, d, p))
            truth.append(math.log(c["ratio"]))
        a = np.asarray(design)
        beta = np.linalg.solve(
            a.T @ a + np.diag([0, 1, 1, 1, 1, 1]), a.T @ np.asarray(truth)
        )
        base[model] = {"coef": beta.tolist(), "upper": upper, "history": len(truth)}
        replay_fail = [c["shape"][0] for c in cells.values() if c["ratio"] is None]
        # Reject all previously observed memory failures even with no competing allocations.
        check(all(t > upper["replay"][-1][0] for t in replay_fail), "unsafe history")
        actions = [
            decide(model, [t, 64, d, p], 24 * GIB, 0, base)
            for t in LENGTHS
            for d, p in CONDITIONS
        ]
        audit[model] = {
            "historical_failures": replay_fail,
            "dry_routes": [a["route"] for a in actions],
        }
    record = {
        "calibration_only": True,
        "rows_sha": digest(src),
        "grid_sha": digest(grid),
        "summary": audit,
    }
    print(json.dumps(record, indent=2))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "schedule_training.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf8"
    )
    (HERE / "policy.json").write_text(
        json.dumps(base, indent=2) + "\n", encoding="utf8", newline="\n"
    )


def grid_cases():
    cases = []
    for i, t in enumerate(LENGTHS):
        for j, (d, p) in enumerate(CONDITIONS):
            rng = np.random.default_rng(602100 + i * 3 + j)
            x = rng.integers(100, 9000, t).tolist()
            donor = list(x)
            donor[round(p * t)] += 1
            cases.append(
                {
                    "id": f"grid-{i:02}-{j}",
                    "phase": "grid",
                    "task": "scaling",
                    "discovery": [{"x": x, "d": donor, "a": 91, "b": 111}],
                    "test": [],
                    "shape": [t, 64, d, p],
                }
            )
    return cases


if __name__ == "__main__":
    fit()
