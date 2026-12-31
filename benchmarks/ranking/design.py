"""Locked design and machine-readable input checks. No model dependencies."""

import hashlib
import json
import math
import os
from pathlib import Path

from policy import grid_cases

BASE = Path(__file__).resolve().parent
MODELS = ("Qwen3-1.7B-Base", "phi-2")
RUNS = [(MODELS[0], "bfloat16"), (MODELS[1], "float32"), (MODELS[0], "float32")]
ATOL = 1e-4
RESTORE = 16 * 2**20
DEADLINE = 90
CAP = 4096
K = 16
BATCH = ["batch8", "graph8", "graph32", "batch64"]
DEV = ["single", "replay32", "replay128", *BATCH, *["check-" + m for m in BATCH]]
DENSITY = 0.2


def same_result(a, b):
    """Cross-platform last-bit differences may affect diagnostics, never the discrete gates."""
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(same_result(v, b[k]) for k, v in a.items())
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(same_result(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-14)
    return type(a) is type(b) and a == b


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    t = p.with_name(p.name + ".tmp")
    with t.open("x", encoding="utf8", newline="\n") as h:
        json.dump(data, h, allow_nan=False, sort_keys=True, indent=2)
        h.write("\n")
    os.replace(t, p)


def seed(*info):
    return int(hashlib.sha256(json.dumps(info).encode()).hexdigest()[:8], 16)


def cases(model, dtype):
    require((model, dtype) in RUNS, "unregistered precision")
    groups = read(BASE / "assignments" / (model + ".json"))
    sizes = {"dev": (2, 2), "fixed": (16, 16), "budget": (12, 16)}
    expected = {
        f"{phase}-{task}-{i:02}"
        for phase, counts in sizes.items()
        for task, count in zip(("arc", "names"), counts, strict=True)
        for i in range(count)
    }
    require(
        {g["id"] for g in groups} == expected and len(groups) == len(expected),
        "missing group",
    )
    ids = set()
    tokens = set()
    for g in groups:
        require(
            g["id"].startswith(g["phase"] + "-" + g["task"] + "-"), "phase mismatch"
        )
        require(
            len(g["discovery"]) == 2
            and len(g["test"]) == (8 if g["task"] == "arc" else 12),
            "roles",
        )
        for row in g["discovery"] + g["test"]:
            x, d = tuple(row["x"]), tuple(row["d"])
            require(x != d and len(x) == len(d) > 0 and row["a"] != row["b"], "pair")
            require(
                row["id"] not in ids and x not in tokens and d not in tokens, "overlap"
            )
            ids.add(row["id"])
            tokens.update([x, d])
    ordered = []
    for phase in ("dev", "fixed", "budget"):
        if phase == "budget" and model == MODELS[0] and dtype == "float32":
            continue
        section = [g for g in groups if g["phase"] == phase]
        ordered.extend(
            sorted(section, key=lambda g: (int(g["id"].split("-")[-1]), g["task"]))
        )
    if dtype == "float32":
        ordered.extend(grid_cases())
    return ordered


def profiles(profile):
    raw = profile.removeprefix("check-")
    if raw == "single":
        return "native", 1, True, 0
    if raw in ("replay32", "replay128"):
        return "replay", int(raw[6:]), True, 0
    require(raw in BATCH, "unknown profile")
    return (
        "native",
        int(raw[5:]),
        raw.startswith("graph"),
        K if profile.startswith("check-") else 0,
    )


def methods(group, chosen):
    phase = group["phase"]
    if phase == "dev":
        names = list(DEV)
    elif phase == "grid":
        names = ["single", "policy"]
    else:
        names = (["single"] if phase == "fixed" else []) + [
            chosen["batch"],
            chosen["checked"],
            chosen["replay"],
        ]
    # Latin rotation by group index within task. Half the grid cells run native first.
    j = (
        int(group["id"].split("-")[-1])
        if phase != "grid"
        else sum(map(int, group["id"].split("-")[1:]))
    )
    offset = (j + int(group["task"] == "names")) % len(names)
    return names[offset:] + names[:offset]


def freeze_choice(dev):
    require(len(dev) == 4, "incomplete development")

    def select(pool, quality):
        scores = []
        for method in pool:
            entries = [g[method] for g in dev]
            if not all(e["resource_ok"] for e in entries):
                continue
            if quality == "bank" and not all(
                e["bank_ok"] and e["top10"] for e in entries
            ):
                continue
            wins = sum(
                int(e["top10"] and e["winner_ok"] and e["verified_ok"]) for e in entries
            )
            scores.append(
                (
                    -wins if quality == "decision" else 0,
                    sum(e["seconds"] for e in entries),
                    method,
                )
            )
        require(scores, "development gate: " + quality)
        return min(scores)[2]

    select(["single"], "bank")
    return {
        "batch": select(BATCH, "time"),
        "checked": select(["check-" + m for m in BATCH], "decision"),
        "replay": select(["replay32", "replay128"], "bank"),
    }


def spec(group):
    phase = group["phase"]
    n = {"dev": 128, "fixed": 256, "budget": CAP, "grid": 64}[phase]
    deadline = DEADLINE if phase == "budget" else None
    return n, deadline, (group["shape"][2] if phase == "grid" else DENSITY)
