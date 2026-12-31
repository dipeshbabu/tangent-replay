"""Local audit of transferred, closed stages. Recompute the predeclared summaries."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from audit import check, read_case


def load(p):
    return json.loads(p.read_bytes())


def paired(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    check(x.shape == y.shape == (40, 3), "Expected 40 templates by three paired seeds")
    effects = (x - y).mean(1)
    rng = np.random.default_rng(327501)
    d = effects[rng.integers(40, size=(50000, 40))].mean(1)
    return {
        "agreement": [float(y.mean()), float(x.mean())],
        "effect": float(effects.mean()),
        "two_sided_95": np.quantile(d, [0.025, 0.975]).tolist(),
        "lower_95": float(np.quantile(d, 0.05)),
        "higher": bool(np.quantile(d, 0.05) > 0),
    }


def allocation(folder, cases):
    names = ["nnsight", "replay"]
    policy = load(folder / "frozen_policies.json")
    for arm in names:
        options = {}
        for k in [
            "search",
            "discover4",
            "discover8",
            "validate",
            "validate8",
            "two-donors",
        ]:
            cells = [cases.get(f"pilot-{k}-{i}", {}).get(arm) for i in range(3)]
            if all(row and row["qualified"] for row in cells):
                options[k] = (
                    sum(r["agreement"] for r in cells),
                    -sum(r["clock"] for r in cells),
                )
        if options:
            check(policy.get(arm) == max(options, key=options.get), "Policy changed")
        else:
            check(arm not in policy, "Invalid profile")
    if set(policy) != set(names):
        return {"status": "no paired policy"}
    results = {}
    rows = {}
    invalid = []
    for arm in names:
        intended = [
            (i, j, f"hold-{i:02}-{j}-{policy[arm]}")
            for i in range(40)
            for j in range(3)
        ]
        rows[arm] = []
        overlaps = []
        for i, j, name in intended:
            cell = cases.get(name, {}).get(arm)
            if not cell or not cell["qualified"]:
                invalid.append([arm, name])
                continue
            r = load(folder / name / "case.json")
            idx = [x["name"] for x in r["requests"]].index(arm)
            with np.load(folder / name / f"arm-{idx}.npz", allow_pickle=False) as z:
                mask = z["masks"][int(z["winner"])]
                if j == 0:
                    first = mask
                elif len(rows[arm]) == i * 3 + j:
                    overlaps.append(np.sum(first & mask) / np.sum(first | mask))
            rows[arm].append(cell)
        if len(rows[arm]) == 120:
            results[arm] = {
                "mean_iou_vs_first_seed": float(np.mean(overlaps)),
                "task_accuracy": sum(r["accuracy"] for r in rows[arm]) / (120 * 24),
                "masks": sum(r["candidate_count"] for r in rows[arm]),
                "seconds": sum(r["clock"] for r in rows[arm]),
            }
    if invalid:
        return {"status": "incomplete, no paired inference", "invalid": invalid}
    scores = {
        arm: np.array([r["agreement"] / r["test_size"] for r in rows[arm]]).reshape(
            40, 3
        )
        for arm in names
    }
    results["primary"] = paired(scores["replay"], scores["nnsight"])
    return results


def cost(folder, cases):
    grid = load(folder / "grid.json")
    if len(grid) != 44:
        return {"coverage": len(grid), "status": "not complete"}
    test = []
    for rec in grid:
        index = next(
            i
            for i in range(44)
            if load(folder / f"intent-{i:02}.json")["shape"] == rec["shape"]
        )
        name = f"grid-{index:02}"
        check((index % 3 == 0) == (rec["phase"] == "test"), "Split mismatch")
        if rec["phase"] != "test":
            continue
        check(
            rec["predicted"] == load(folder / f"intent-{index:02}.json")["predicted"],
            "Changed choice",
        )
        if name not in cases or not all(r["qualified"] for r in cases[name].values()):
            continue
        pred = rec["predicted"]
        times = {k: r["clock"] for k, r in cases[name].items()}
        test.append(
            [times[pred], min(times.values()), times["native"], times["replay"]]
        )
    if len(test) != 15:
        return {
            "status": "qualification incomplete",
            "eligible": len(test),
            "required": 15,
        }
    t = np.array(test)
    return {
        "heldout_total_seconds": dict(
            zip(
                ["policy", "oracle", "native", "replay"],
                t.sum(axis=0).tolist(),
                strict=True,
            )
        ),
        "correct_choices": int((t[:, 0] == t[:, 1]).sum()),
        "median_regret": float(np.median(t[:, 0] / t[:, 1] - 1)),
        "max_regret": float(np.max(t[:, 0] / t[:, 1] - 1)),
    }


def verify(folder, manifest):
    rec = load(folder / "status.json")
    for k, h in rec["source"].items():
        check(manifest["bench/" + k] == h, "Source mismatch")
    key = rec["model"]["model"].split("/")[-1]
    check(
        manifest["assignments/" + key + ".json"] == rec["input_sha256"],
        "Assignment mismatch",
    )
    check("RTX 3090" in rec["gpu"], "Wrong device")
    cases = {}
    missing = []
    for p in sorted(folder.glob("*/case.json")):
        log = load(p)
        if log["state"] != "closed":
            missing.append(p.parent.name)
            continue
        result = read_case(p.parent)
        reported = load(p.parent / "audit.json")
        check(len(result) == len(reported), "Missing cell")
        for x, y in zip(result, reported, strict=True):
            for name in x:
                if isinstance(x[name], float):
                    check(abs(x[name] - y[name]) < 1e-9, "Metric mismatch")
                else:
                    check(x[name] == y[name], name + " mismatch")
        cases[p.parent.name] = {r["name"]: r for r in result}
    summary = {
        "state": rec["state"],
        "closed_cases": len(cases),
        "incomplete_cases": missing,
        "requests": sum(map(len, cases.values())),
        "failed_qualification": sum(
            not row["qualified"] for case in cases.values() for row in case.values()
        ),
    }
    if rec["phase"] == "allocate" and (folder / "frozen_policies.json").exists():
        summary["allocation"] = allocation(folder, cases)
    if rec["phase"] == "scale" and (folder / "grid.json").exists():
        summary["selector"] = cost(folder, cases)
    if (folder / "anchors.npz").exists():
        with np.load(folder / "anchors.npz", allow_pickle=False) as f:
            summary["all_kept_error"] = float(
                np.max(abs(f["clean"] - f["reference"][0]))
            )
            summary["anchor_top1"] = bool(
                np.array_equal(f["reference"].argmax(1), f["replay"].argmax(1))
            )
    return {"summary": summary, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    m = load(args.manifest)
    print(
        json.dumps(
            {
                d.parent.name: verify(d.parent, m)
                for d in args.records.glob("*/status.json")
            },
            indent=2,
            allow_nan=False,
        )
    )
