"""Hardware-calibrated scheduler and paired held-out comparison."""

import math

import numpy as np

from design import check, seed

GIB = 2**30
POLICIES = ["single", "length", "batch-policy", "learned"]


def calibration():
    for i, t in enumerate([64, 128, 256, 512]):
        for j, (rho, q) in enumerate([(0.1, 0.75), (0.65, 0.0)]):
            tag = f"cal-{i}-{j}"
            x = (
                np.random.default_rng(seed("reports", tag))
                .integers(200, 5000, size=t)
                .tolist()
            )
            donor = x.copy()
            donor[round(q * t)] += 1
            yield tag, {"x": x, "d": donor, "a": 212, "b": 120}, rho, q


def candidates(t):
    return ["native", "replay32"] + (
        ["eager8", "graph8", "eager32"] if t <= 256 else []
    )


def features(t, d, p):
    return [1.0, math.log2(t / 128), d, p, d * p, d * math.log2(t / 128)]


def fit(rows):
    models = {}
    for name in candidates(64):
        usable = [v for v in rows if v["method"] == name]
        if not usable or any(not r["ok"] for r in usable):
            continue
        x = np.array([features(*r["shape"]) for r in usable])
        y = np.log([r["seconds"] for r in usable])
        coef = np.linalg.solve(x.T @ x + np.diag([0] + [0.2] * 5), x.T @ y)
        limits = []
        for t in sorted({r["shape"][0] for r in usable}):
            peak = max(r["peak"] for r in usable if r["shape"][0] <= t)
            limits.append([t, math.ceil(1.15 * peak)])
        models[name] = {"coef": coef.tolist(), "limits": limits}
    check("native" in models, "native did not qualify in calibration")
    return models


def decide(rule, model, t, d, q, capacity):
    if rule == "single" or t > 512:
        return "native"
    admitted = {}
    for name, m in model.items():
        if rule == "batch-policy" and name.startswith("replay"):
            continue
        estimate = next((b for length, b in m["limits"] if t <= length), None)
        if estimate is not None and estimate <= capacity:
            admitted[name] = sum(
                a * b for a, b in zip(features(t, d, q), m["coef"], strict=True)
            )
    check("native" in admitted, "insufficient native headroom")
    if rule == "length":
        return "replay32" if t <= 256 and "replay32" in admitted else "native"
    return min(admitted, key=lambda tag: (admitted[tag], tag))


def uniform(width, d, tag):
    rng = np.random.default_rng(seed(tag, "random"))
    out = np.zeros((64, width), bool)
    for v in out:
        v[rng.choice(width, max(1, round(width * d)), replace=False)] = True
    check(len(np.unique(out, axis=0)) == 64, "uniform collision")
    return out
