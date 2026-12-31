"""Audit all raw files and reconstruct the predeclared paired comparisons locally."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from audit import load, run_audit
from design import (
    HERE,
    LAYOUT,
    ORDER,
    STAGES,
    check,
    choose,
    grid,
    groups,
    read,
    save,
    seed,
    sha,
)
from schedule import POLICIES, audit_grid, calibration, candidates, fit, uniform


def equivalent(x, y):
    if isinstance(x, dict):
        return (
            isinstance(y, dict)
            and x.keys() == y.keys()
            and all(equivalent(x[k], y[k]) for k in x)
        )
    if isinstance(x, list):
        return (
            isinstance(y, list)
            and len(x) == len(y)
            and all(equivalent(a, b) for a, b in zip(x, y, strict=True))
        )
    if isinstance(x, float) and isinstance(y, float):
        return math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-13)
    return type(x) is type(y) and x == y


def interval(values, idx):
    a = np.asarray(values, float)
    check(len(a) == len(idx[0]) and np.isfinite(a).all(), "bad panel")
    dist = a[idx].mean(1)
    return {
        "mean": float(a.mean()),
        "lo95": float(np.quantile(dist, 0.05)),
        "interval": np.quantile(dist, [0.025, 0.975]).tolist(),
        "plus": int((a > 0).sum()),
        "minus": int((a < 0).sum()),
        "ties": int((a == 0).sum()),
    }


def summarize(records, key):
    check(len(records) == 24, "incomplete confirmation")
    idx = np.random.default_rng(seed("paired", key)).integers(24, size=(50000, 24))
    result = {"n": 24, "arms": {}, "paired": {}}
    for m in ORDER:
        items = [r["arms"][m] for r in records]
        fields = [
            "top10",
            "same_winner",
            "bank_ok",
            "resources",
            "ties_ok",
            "bound_exceeded",
            "consensus_agrees",
            "fidelity",
            "correct",
        ]
        totals = {k: sum(int(x[k]) for x in items) for k in fields}
        totals["changed_sets"] = sum(x["selection_flips"] > 0 for x in items)
        totals["extra_masks_rescored"] = sum(x["k"] for x in items)
        totals["peak_reserved"] = max(x["reserved"] for x in items)
        totals["seconds"] = sum(x["seconds"] for x in items)
        totals["charged"] = sum(x["charged"] for x in items)
        result["arms"][m] = totals
    result["complete"] = all(a["resources"] == 24 for a in result["arms"].values())
    if not result["complete"]:
        return result
    result["positive_control"] = {
        "prefers_target": sum(r["clean"]["prefers_target"] for r in records),
        "n": sum(r["clean"]["n"] for r in records),
    }
    for m in ORDER:
        items = [r["causal"]["sets"][m] for r in records]
        for f in ("raw", "control", "net"):
            result["arms"][m][f] = [
                interval([v[f][k] for v in items], idx) for k in range(2)
            ]
        if m == "replay":
            continue
        c = {}
        for k, component in enumerate(("ablation", "restoration")):
            c[component] = interval(
                [
                    r["causal"]["sets"]["replay"]["net"][k]
                    - r["causal"]["sets"][m]["net"][k]
                    for r in records
                ],
                idx,
            )
        c["seconds_saved"] = interval(
            [r["arms"][m]["charged"] - r["arms"]["replay"]["charged"] for r in records],
            idx,
        )
        c["fidelity_points"] = interval(
            [
                100
                * (r["arms"]["replay"]["fidelity"] - r["arms"][m]["fidelity"])
                / r["clean"]["n"]
                for r in records
            ],
            idx,
        )
        c["top10_difference"] = interval(
            [
                int(r["arms"]["replay"]["top10"]) - int(r["arms"][m]["top10"])
                for r in records
            ],
            idx,
        )
        result["paired"][m] = c
    return result


def scheduler(folder, tag):
    L, H = LAYOUT[tag]
    cal = []
    data = []
    for j, (label, row, d, q) in enumerate([*calibration(), *grid()]):
        path = folder / label
        if j == 8:
            policy = read(folder / "calibration.json")
            check(equivalent(fit(cal), policy), "calibration mismatch")
        for rel, h in read(path / "seal.json").items():
            check(sha(path / rel) == h, "grid drift")
        t = len(row["x"])
        names = list(POLICIES) if j >= 8 else candidates(t)
        shift = j % len(names)
        summary = audit_grid(
            path,
            label,
            t,
            d,
            q,
            names[shift:] + names[:shift],
            policy if j >= 8 else {},
            uniform(L * (H + 1), d, label),
        )
        check(equivalent(read(path / "review.json"), summary), "grid transfer mismatch")
        if j >= 8:
            data.append({x["rule"]: x for x in summary})
        else:
            cal += summary
    result = {
        m: {
            "runs": len(data),
            "qualified": sum(r[m]["ok"] for r in data),
            "seconds": sum(r[m]["seconds"] for r in data),
            "peak": max(r[m]["peak"] for r in data),
            "routes": [r[m]["method"] for r in data],
        }
        for m in POLICIES
    }
    return result


def main(path):
    for n, h in read(HERE / "freeze.json").items():
        check(sha(HERE / n) == h, "source integrity")
    index = read(path / "transfers.json")
    check(
        set(index)
        == {
            p.relative_to(path).as_posix()
            for p in path.rglob("*")
            if p.is_file() and p != path / "transfers.json"
        },
        "coverage",
    )
    for n, h in index.items():
        check(sha(path / n) == h, "hash mismatch")
    claim = read(path / "claim.json")
    check(claim["freeze"] == sha(HERE / "freeze.json"), "source mismatch")
    events = [json.loads(l) for l in (path / "events.jsonl").read_text().splitlines()]
    check(
        events[-1]["event"] == "closed" and events[-1]["time"] <= claim["expires"],
        "not closed",
    )
    check(
        [e["stage"] for e in events if e["event"] == "exit" and not e["rc"]]
        == list(range(4)),
        "incomplete stages",
    )
    out = {
        "claim": claim,
        "end": events[-1]["time"],
        "transfer": sha(path / "transfers.json"),
        "stages": {},
    }
    for tag, dt in STAGES:
        label = tag + "-" + dt
        folder = path / label
        state = read(folder / "status.json")
        check(state["state"] == "closed" and state["completed"] == 52, "missing model")
        dev = []
        chosen = None
        tests = {"arc": [], "agreement": []}
        for g in groups(tag):
            if not g["dev"] and chosen is None:
                chosen = choose(dev)
                check(chosen == read(folder / "selection.json"), "selection drift")
            box = folder / g["id"]
            if dt == "bfloat16":
                first = load(path / (tag + "-float32") / g["id"] / "bank.npz")
                second = load(box / "bank.npz")
                check(
                    all(np.array_equal(first[k], second[k]) for k in first),
                    "bank drift",
                )
            r = run_audit(box, tag, g, chosen)
            check(
                equivalent(r, read(box / "review.json")),
                "local audit failed " + label + "/" + g["id"],
            )
            if g["dev"]:
                dev.append(r["arms"])
            else:
                tests[g["task"]].append(r)
        part = {k: summarize(v, label + k) for k, v in tests.items()}
        part["choice"] = chosen
        if dt == "float32":
            part["grid"] = scheduler(folder, tag)
        out["stages"][label] = part
        print("verified", label, flush=True)
    primary = out["stages"]["Qwen3-1.7B-Base-bfloat16"]["arc"]
    out["joint_pass"] = bool(
        primary["complete"]
        and primary["positive_control"]["prefers_target"] >= 58
        and primary["arms"]["replay"]["bank_ok"] == 24
        and all(
            primary["paired"]["verify16"][k]["lo95"] > 0
            and primary["arms"]["replay"]["net"][i]["lo95"] > 0
            for i, k in enumerate(["ablation", "restoration"])
        )
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    check(
        not args.output.exists()
        and not args.output.resolve().is_relative_to(args.records.resolve()),
        "use new output path",
    )
    save(args.output, main(args.records))
