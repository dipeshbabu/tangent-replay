"""Shared case enumeration for measurement and independent CPU reconstruction."""

import time

import numpy as np

from design import LAYOUT, check, read, save
from plan import cases, selection
from schedule import fit
from statistics_cpu import effects_study, factor_study, policy_study
from verify import inspect, proposal

STAGES = [(m, s) for s in ("propose", "reports", "factor", "policy") for m in LAYOUT]


def equal(x, y):
    if isinstance(x, dict):
        return (
            isinstance(y, dict)
            and set(x) == set(y)
            and all(equal(a, y[k]) for k, a in x.items())
        )
    if isinstance(x, list):
        return (
            isinstance(y, list)
            and len(y) == len(x)
            and all(equal(a, b) for a, b in zip(x, y))
        )
    if isinstance(x, float):
        return isinstance(y, float) and bool(np.isclose(x, y, atol=1e-12, rtol=1e-10))
    return type(x) == type(y) and x == y


def folder(r, m, s):
    return r / (m + "-" + s)


def model_fit(cal, exhaustive):
    restrict = [a for a in cal if not a["method"].startswith("replay")]
    profiles = {}
    overhead = {}
    for mode, data in [("batch-policy", restrict), ("learned", cal)]:
        t = time.perf_counter()
        profiles[mode] = fit(data)
        overhead[mode] = time.perf_counter() - t + exhaustive
    # The learned rule fits each candidate independently.
    check(
        equal(
            profiles["batch-policy"],
            {
                k: v
                for k, v in profiles["learned"].items()
                if not k.startswith("replay")
            },
        ),
        "policy isolation",
    )
    return profiles["learned"], overhead


def run(r, model, stage, net=None, guard=lambda: None):
    live = net is not None
    if live:
        from execute import execute, propose_once
    root = folder(r, model, stage)
    if live:
        root.mkdir()
    dims = LAYOUT[model]
    frozen = None
    policy = None
    dev = []
    cal = []
    cells = []
    ref = 0.0
    setup = None
    if stage == "factor":
        frozen = read(folder(r, model, "reports") / "frozen.json")
    sequence = list(cases(stage, model))
    for i, c in enumerate(sequence):
        guard()
        if stage == "reports" and i == 4:
            frozen = selection(dev)
            if live:
                save(root / "frozen.json", frozen)
            else:
                check(equal(read(root / "frozen.json"), frozen), "choice mismatch")
        if stage == "policy" and i == 8:
            policy, overhead = model_fit(cal, ref)
            if live:
                save(root / "calibration.json", {"policy": policy, "setup": overhead})
            old = read(root / "calibration.json")
            check(equal(policy, old["policy"]), "fitting")
            # Use the original coefficients after checking numerical agreement.
            policy = old["policy"]
            setup = old["setup"]
            check(
                set(setup) == {"learned", "batch-policy"}
                and all(x >= ref for x in setup.values()),
                "calibration timing",
            )
        p = root / c["name"]
        if live:
            save(
                root / "status.json",
                {
                    "state": "running",
                    "name": c["name"],
                    "done": i,
                    "expected": len(sequence),
                    "started": time.time(),
                },
            )
            p.mkdir()
            print(stage, model, i + 1, c["name"], flush=True)
        if stage == "propose":
            if live:
                propose_once(net, c, p, guard)
            proposal(c, p, dims)
            continue
        src = folder(r, model, "propose") / c["name"] if stage == "reports" else None
        if live:
            row = execute(net, c, p, dims, guard, frozen, policy, src)
        else:
            row = inspect(c, p, dims, frozen, policy, src)
            check(equal(read(p / "review.json"), row), "audit drift " + str(p))
        if stage == "reports" and c["group"]["dev"]:
            dev.append(row)
        elif stage == "policy" and c["rep"] < 0:
            ref += next(iter(row.values()))["reference"]
            for k in c["order"]:
                z = row[k]
                cal.append(
                    {
                        "method": k,
                        "seconds": z["production"],
                        "shape": c["shape"],
                        "ok": z["ok"],
                        "peak": z["peak"],
                    }
                )
        else:
            cells.append((c, row))
    if live:
        save(
            root / "status.json",
            {"state": "closed", "done": len(sequence), "end": time.time()},
        )
        return
    check(
        {p.name for p in root.iterdir() if p.is_dir()} == {c["name"] for c in sequence},
        "case inventory",
    )
    st = read(root / "status.json")
    check(st["state"] == "closed" and st["done"] == len(sequence), "incomplete")
    if stage == "reports":
        return effects_study([v for c, v in cells], frozen, model)
    if stage == "factor":
        return factor_study(cells)
    if stage == "policy":
        return policy_study(cells, cal, setup)
    return {"groups": len(sequence)}
