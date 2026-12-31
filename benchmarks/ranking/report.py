"""Fail-closed, independent NumPy audit of a downloaded run. Never import PyTorch."""

import argparse
import math
from pathlib import Path

import numpy as np

from audit import audit_case
from design import (
    BASE,
    RUNS,
    cases,
    digest,
    freeze_choice,
    methods,
    read,
    require,
    same_result,
    seed,
    write,
)

DRAWS = 50000


def interval(values, idx):
    values = np.asarray(values, dtype=float)
    reps = values[idx].mean(1)
    return {
        "mean": float(values.mean()),
        "interval95": np.quantile(reps, [0.025, 0.975]).tolist(),
        "lower95": float(np.quantile(reps, 0.05)),
    }


def paired_decisions(a, b):
    wins = sum(m and not n for m, n in zip(a, b, strict=True))
    losses = sum(n and not m for m, n in zip(a, b, strict=True))
    n = wins + losses
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(a) - n,
        "exact_two_sided": min(
            1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (2**n)
        ),
    }


def panel(records, chosen, phase, task, tag):
    rows = [
        r
        for case, r in records
        if case["phase"] == phase and (case["task"] == task or task == "combined")
    ]
    grid = phase == "grid"
    expected = (
        24
        if grid
        else (
            32
            if task == "combined"
            else 12
            if phase == "budget" and task == "arc"
            else 16
        )
    )
    require(len(rows) == expected, "missing panel")
    methods_order = sorted(rows[0])
    summary = {"units": len(rows), "arms": {}}
    for name in methods_order:
        v = [r[name] for r in rows]
        summary["arms"][name] = {
            field: sum(bool(e[field]) for e in v)
            for field in ("bank_ok", "winner_ok", "resource_ok", "top10", "verified_ok")
        }
        summary["arms"][name].update(
            total_seconds=sum(e["seconds"] for e in v),
            max_reserved_bytes=max(e["peak"] for e in v),
            masks=sum(e["count"] for e in v),
            qualified_masks=sum(e["count"] for e in v if e["bank_ok"]),
            altered_component_sets=sum(e["component_flips"] > 0 for e in v),
            heldout_consensus_flips=sum(e.get("consensus_disagreements", 0) for e in v),
            heldout_winner_flips=sum(e.get("winner_disagreements", 0) for e in v),
        )
    summary["resource_complete"] = all(
        e["resource_ok"] for r in rows for e in r.values()
    )
    if not summary["resource_complete"]:
        summary["inference"] = "withheld for incomplete or over-budget workload"
        return summary
    idx = np.random.default_rng(seed("spot-bootstrap", tag, phase, task)).integers(
        0, len(rows), (DRAWS, len(rows))
    )
    if task == "combined":
        require(phase == "fixed", "only balanced fixed work can be combined")
        idx = (idx // 2) * 2 + (np.arange(len(rows)) % 2)
    left = "policy" if grid else chosen["replay"]
    if grid:
        summary["routes"] = [r["policy"]["route"] for r in rows]
        summary["time_only_overrides"] = sum(
            not r["policy"]["admitted_replay"] and r["policy"]["forecast_ratio"] > 1.05
            for r in rows
        )
        summary["fully_charged_seconds_saved"] = (
            summary["arms"]["single"]["total_seconds"]
            - summary["arms"]["policy"]["total_seconds"]
        )
        if not all(e["bank_ok"] for r in rows for e in r.values()):
            summary["inference"] = "no scheduling claim on invalid score coverage"
            return summary
    summary["contrasts"] = {}
    for right in methods_order:
        if left == right:
            continue
        aa, bb = ([r[n] for r in rows] for n in [left, right])
        c = {
            "seconds_saved": interval(
                [b["seconds"] - a["seconds"] for a, b in zip(aa, bb, strict=True)], idx
            )
        }
        if not grid:
            valid = lambda r: bool(r["top10"] and r["winner_ok"] and r["verified_ok"])
            c["top10_decision"] = paired_decisions(
                [valid(m) for m in aa], [valid(m) for m in bb]
            )
            c["fidelity_difference_points"] = interval(
                [
                    100 * (a["fidelity"] - b["fidelity"])
                    for a, b in zip(aa, bb, strict=True)
                ],
                idx,
            )
            for n, v in [(left, aa), (right, bb)]:
                for field in ("fidelity", "accuracy", "full_accuracy"):
                    summary["arms"][n][field] = float(np.mean([q[field] for q in v]))
            counts = [sum(m["count"] for m in v) for v in [aa, bb]]
            c["count_ratio"] = counts[0] / counts[1]
            c["throughput_ratio"] = (
                c["count_ratio"]
                * sum(m["seconds"] for m in bb)
                / sum(m["seconds"] for m in aa)
            )
        summary["contrasts"][left + " minus " + right] = c
    return summary


def review(root):
    files = read(root / "transfers.json")
    require(
        set(files)
        == {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and p != root / "transfers.json"
        },
        "transfer manifest",
    )
    for f, h in files.items():
        p = root / f
        require(
            p.resolve().is_relative_to(root.resolve()) and digest(p) == h,
            "transfer mismatch",
        )
    for f, h in read(BASE / "freeze.json").items():
        require(digest(BASE / f) == h, "local source mismatch")
    manifest = digest(BASE / "freeze.json")
    claim = read(root / "claim.json")
    require(manifest == claim["manifest"], "remote freeze mismatch")
    import json

    events = [json.loads(s) for s in (root / "events.jsonl").read_text().splitlines()]
    require(
        events[-1]["kind"] == "closed" and events[-1]["utc"] <= claim["expires"],
        "incomplete controller",
    )
    require(
        [r["index"] for r in events if r["kind"] == "exit" and r["rc"] == 0]
        == list(range(len(RUNS))),
        "controller coverage",
    )
    output = {
        "manifest": manifest,
        "controller_seconds": events[-1]["utc"] - claim["started"],
    }
    for model, dtype in RUNS:
        key = f"{model}-{dtype}"
        folder = root / key
        state = read(folder / "status.json")
        plan = cases(model, dtype)
        require(
            state["source"] == manifest
            and state["state"] == "closed"
            and state["completed"] == len(plan),
            "stage coverage",
        )
        require(
            state["assignment"] == digest(BASE / "assignments" / (model + ".json")),
            "wrong assignment",
        )
        require(
            {p.name for p in folder.iterdir() if p.is_dir()} == {g["id"] for g in plan},
            "unplanned cases",
        )
        dev = []
        chosen = None
        collected = []
        for g in plan:
            if g["phase"] != "dev" and chosen is None:
                chosen = freeze_choice(dev)
                require(
                    read(folder / "selection.json") == chosen, "frozen choice mismatch"
                )
            case = folder / g["id"]
            report = audit_case(case, model, g, methods(g, chosen))
            require(
                same_result(report, read(case / "review.json")),
                "remote/local audit disagreement",
            )
            if g["phase"] == "dev":
                dev.append(report)
            else:
                collected.append((g, report))
        panels = {}
        for phase, task in sorted(
            {(g["phase"], g["task"]) for g, _ in collected} | {("fixed", "combined")}
        ):
            panels[phase + "_" + task] = panel(collected, chosen, phase, task, key)
        output[key] = {
            "choice": chosen,
            "panels": panels,
            "reference_seconds": sum(
                read(folder / g["id"] / "case.json")["reference_seconds"] for g in plan
            ),
        }
    primary = output[RUNS[0][0] + "-" + RUNS[0][1]]
    p = primary["panels"]["fixed_combined"]
    c = primary["choice"]
    decision = {"complete": p["resource_complete"]}
    if decision["complete"]:
        point = p["contrasts"][c["replay"] + " minus " + c["checked"]]["top10_decision"]
        decision.update(point)
        decision["replay_superiority"] = (
            point["wins"] > point["losses"]
            and point["exact_two_sided"] < 0.05
            and p["arms"][c["replay"]]["bank_ok"] == 32
        )
    output["primary_top10"] = decision
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    require(
        not args.output.exists()
        and not args.output.resolve().is_relative_to(args.records.resolve()),
        "use an unused output outside the transfer",
    )
    write(args.output, review(args.records))
    print("All registered stages verified")
