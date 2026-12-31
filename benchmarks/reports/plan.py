"""Prespecified workloads. No device calls, tuning on evaluation data or runtime downloads."""

import numpy as np

from design import HERE, check, priority, rank, read, seed
from schedule import calibration, candidates, decide, uniform

METHODS = ("native", "raw", "fix16", "fix32e", "fix32g", "fix64", "adaptive", "replay")
FACTOR = ("native", "raw", "fix32", "replay")
POLICY = ("single", "length", "batch-policy", "learned")
REPEATS = 8
CYCLE = 12
MARGIN = 16 * 2**20
BUDGET = 0.80
MAX_HOURS = 16
DRAWS = 50000


def rotate(names, i):
    shift = i % len(names)
    return list(names[shift:] + names[:shift])


def groups(model):
    a = read(HERE / "assignments" / (model + ".json"))
    excluded = set(read(HERE / "assignments/provenance.json")["earlier_arc_ids"])
    ids = set()
    questions = set()
    tokens = set()
    check(len(a) == 28, "group count")
    for i, g in enumerate(a):
        check(g["id"] == f"arc-{i:02}" and g["dev"] == (i < 4), "split")
        check(
            len(g["discovery"]) == 2
            and sorted(x["answer"] for x in g["test"]) == list("ABCD"),
            "roles",
        )
        for j, row in enumerate(g["discovery"] + g["test"]):
            k = row["id"].split("/")[-1]
            check(
                k not in ids | excluded and row["question_key"] not in questions,
                "input reuse",
            )
            check(row["id"].startswith("train/") == bool(i < 4 or j < 2), "wrong split")
            ids.add(k)
            questions.add(row["question_key"])
            check(
                row["a"] != row["b"] and 0 < len(row["x"]) == len(row["d"]) <= 128,
                "alignment",
            )
            for key in ("x", "d"):
                seq = tuple(row[key])
                check(seq not in tokens, "token overlap")
                tokens.add(seq)
    return a


def cases(stage, model):
    if stage in ("propose", "reports"):
        for i, g in enumerate(groups(model)):
            yield {
                "name": g["id"],
                "group": g,
                "order": rotate(METHODS, i - 4),
                "n": 256,
            }
    if stage == "factor":
        for rep in range(REPEATS):
            base = rep // 2
            ordered = [
                (t, p, d)
                for t in (32, 96, 192)
                for p in (0.0, 0.5, 0.875)
                for d in (0.20, 0.60)
            ]
            rng = np.random.default_rng(seed("order", rep))
            rng.shuffle(ordered)
            for t, p, d in ordered:
                name = f"f-{rep}-{t}-{int(1000 * p)}-{int(d * 100)}"
                content = (
                    np.random.default_rng(seed("content", base))
                    .integers(200, 5000, 192)
                    .tolist()
                )
                yield {
                    "name": name,
                    "order": rotate(FACTOR, (t // 32) + int(p * 8) + int(d * 5) + rep),
                    "n": 64,
                    "shape": [t, d, p],
                    "rep": rep,
                    "bank": f"factor-{base}-{d}",
                    "row": pair(content[-t:], p),
                }
    if stage == "policy":
        for i, (name, row, d, p) in enumerate(calibration()):
            t = len(row["x"])
            yield {
                "name": name,
                "row": row,
                "shape": [t, d, p],
                "order": rotate(candidates(t), i),
                "n": 64,
                "bank": name,
                "rep": -1,
            }
        for rep in range(CYCLE):
            grid = [
                (t, p, d)
                for t in (48, 128, 384)
                for p in (0.0, 0.75)
                for d in (0.20, 0.72)
            ]
            np.random.default_rng(seed("policy-order", rep)).shuffle(grid)
            for j, (t, p, d) in enumerate(grid):
                name = f"s-{rep}-{t}-{int(p * 100)}-{int(d * 100)}"
                x = (
                    np.random.default_rng(seed("policy", name))
                    .integers(200, 5000, t)
                    .tolist()
                )
                yield {
                    "name": name,
                    "shape": [t, d, p],
                    "order": rotate(POLICY, j + rep),
                    "n": 64,
                    "bank": name,
                    "rep": rep,
                    "row": pair(x, p),
                }


def pair(x, p):
    donor = x.copy()
    donor[round(p * len(x))] += 1
    return {"x": x, "d": donor, "a": 87, "b": 116}


def selection(development):
    check(len(development) == 4, "development missing")
    allowed = [
        m
        for m in ("fix32e", "fix32g")
        if all(
            r[m]["resources"] and r[m]["verified_error"] <= 1e-4 and r[m]["vector_ok"]
            for r in development
        )
    ]
    check(allowed, "no eligible width 32")
    pick = min(allowed, key=lambda m: (sum(r[m]["search"] for r in development), m))
    return {
        "fix32": pick,
        "delta": max(r["raw"]["maxerr"] for r in development),
        "budget": BUDGET
        * 24
        * float(np.median([r["native"]["total"] for r in development])),
    }


def profile(m):
    if m == "native":
        return ("native", 1, True)
    if m.startswith("replay"):
        return ("replay", int(m[6:] or 128), True)
    if m.startswith("graph"):
        return ("native", int(m[5:]), True)
    if m.startswith("eager"):
        return ("native", int(m[5:]), False)
    check(m in METHODS, "unknown method")
    return ("native", 64, False)


def route(m, case, profile32, policy, capacity):
    if m == "fix32":
        return profile32["fix32"]
    if m not in POLICY:
        return m
    t, d, p = case["shape"]
    if m == "length":
        return "replay32" if t <= 256 else "native"
    return decide(m, policy, t, d, p, capacity)


def bank_for(spec, dims):
    return uniform(dims[0] * (dims[1] + 1), spec["shape"][1], "new-" + spec["bank"])


def top(a):
    if "rescored" in a:
        return a["shortlist"][rank(a["rescored"], a["targets"])][:10]
    return rank(a["values"], a["targets"])[:10]


def interventions(bank, order, dims, label):
    keep = bank[order[:10]].sum(0) >= 8
    empty = np.zeros_like(keep)
    tests = [~empty, empty, ~keep, keep]
    for j in range(4):
        control = priority(keep, dims, "fresh-" + label, j)
        tests.extend([~control, control])
    return np.stack(tests)


def estimate(logits):
    z = logits[:, :, 0].astype(float) - logits[:, :, 1].astype(float)
    a = z[:, 0, None] - z[:, 2::2]
    b = z[:, 3::2] - z[:, 1, None]
    return np.stack([a[:, 0] - a[:, 1:].mean(1), b[:, 0] - b[:, 1:].mean(1)], axis=1)
