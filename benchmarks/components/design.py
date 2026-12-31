"""Deterministic protocol. All confirmation data and model profiles are preassigned."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 256
TOL = 1e-4
LAYOUT = {"Qwen3-1.7B-Base": (28, 16), "SmolLM2-1.7B": (24, 32)}
STAGES = [(m, dt) for m in LAYOUT for dt in ("float32", "bfloat16")]
SHAMS = 4
ORDER = ("native", "raw", "verify16", "adaptive", "replay")
DEV = (
    "native",
    "eager8",
    "graph8",
    "eager32",
    "graph32",
    "eager64",
    "replay32",
    "replay128",
)
LENGTHS = (48, 96, 192, 256, 384, 512, 768, 1024)
SCENARIOS = ((0.08, 0.75), (0.2, 0.25), (0.72, 0.0))


def check(x, msg):
    if not x:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, record):
    temp = p.with_suffix(p.suffix + ".tmp")
    with temp.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temp, p)


def seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16)


def groups(model):
    rows = read(HERE / "assignments" / (model + ".json"))
    expect = {f"{t}-{i:02}" for i in range(26) for t in ("arc", "agreement")}
    check(len(rows) == 52 and {g["id"] for g in rows} == expect, "group coverage")
    used = set()
    ids = set()
    for g in rows:
        check(
            g["dev"] == (int(g["id"][-2:]) < 2) and g["task"] == g["id"].split("-")[0],
            "split",
        )
        check(len(g["discovery"]) == 2 and len(g["test"]) == 4, "role coverage")
        for r in g["discovery"] + g["test"]:
            x, d = map(tuple, (r["x"], r["d"]))
            check(
                x != d
                and len(x) == len(d)
                and x not in used
                and d not in used
                and r["a"] != r["b"],
                "alignment or overlap",
            )
            check(r["id"] not in ids, "repeated ID")
            ids.add(r["id"])
            used.update((x, d))
    return rows


def methods(g):
    seq = list(DEV if g["dev"] else ORDER)
    i = int(g["id"][-2:])
    offset = (i + 2 * int(g["task"] == "arc")) % len(seq)
    return seq[offset:] + seq[:offset]


def profile(name, selection):
    if name in ("raw", "verify16", "adaptive"):
        return profile(selection["batch"], None)
    if name == "replay":
        return profile(selection["replay"], None)
    if name == "native":
        return ("native", 1, True)
    if name.startswith("replay"):
        return ("replay", int(name[6:]), True)
    if name.startswith("graph"):
        return ("native", int(name[5:]), True)
    if name.startswith("eager"):
        return ("native", int(name[5:]), False)
    raise ValueError(name)


def choose(rows):
    check(len(rows) == 4, "development coverage")
    result = {}
    for typ, names in [
        ("batch", DEV[1:6]),
        ("replay", DEV[6:]),
        ("native", ["native"]),
    ]:
        choices = []
        for name in names:
            arms = [r[name] for r in rows]
            if not all(a["resources"] for a in arms):
                continue
            if typ != "batch" and not all(a["bank_ok"] and a["top10"] for a in arms):
                continue
            choices.append((sum(a["seconds"] for a in arms), name))
        check(choices, "no eligible development " + typ)
        result[typ] = min(choices)[1]
    result["delta"] = max(row[result["batch"]]["maxerr"] for row in rows)
    return result


def rank(v, t):
    return np.argsort(np.square(v.astype(float) - t[:, None]).mean(0), kind="stable")


def consensus(masks, order):
    return masks[order[:10]].sum(0) >= 8


def priority(mask, dims, group, j):
    # Preservation of layer bands and component type, including the empty set.
    L, H = dims
    x = mask.reshape(L, H + 1)
    out = np.zeros_like(x)
    rng = np.random.default_rng(seed("control", group, j))
    for layers in np.array_split(np.arange(L), 4):
        for col in (np.arange(H), [H]):
            grid = np.ix_(layers, col)
            slots = x[grid]
            scores = rng.random(slots.shape)
            if mask.sum() == 1 and slots.sum() == 1 and slots.size > 1:
                scores[slots] = np.inf
            y = np.zeros_like(slots)
            y.flat[np.argsort(scores.ravel())[: slots.sum()]] = True
            out[grid] = y
    return out.ravel()


def interventions(masks, orders, dims, group, shams=SHAMS):
    refs = {k: consensus(masks, v) for k, v in orders.items()}
    registry = {}
    bank = []

    def register(mask):
        x = mask.tobytes()
        if x not in registry:
            registry[x] = len(bank)
            bank.append(mask.copy())
        return registry[x]

    def pair(s):
        return [register(~s), register(s)]

    empty = np.zeros(masks.shape[1], dtype=bool)
    spec = {"full": register(~empty), "donor": register(empty), "sets": {}, "units": {}}
    delta = empty.copy()
    for name, s in refs.items():
        delta |= s ^ refs["reference"]
        spec["sets"][name] = {
            "real": pair(s),
            "matched": [pair(priority(s, dims, group, j)) for j in range(shams)],
            "winner": register(masks[orders[name][0]]),
        }
    # Probe recurrent individual components even when all shortlists agree.
    spec["leaders"] = {}
    columns = np.arange(masks.shape[1])
    mlp = columns % (dims[1] + 1) == dims[1]
    for name, order in orders.items():
        votes = masks[order[:10]].sum(0)
        leaders = []
        for subset in [~mlp, mlp]:
            idx = columns[subset]
            k = int(idx[np.argmax(votes[subset])])
            if votes[k] == 0:
                leaders.append(None)
            else:
                leaders.append(k)
                delta[k] = True
        spec["leaders"][name] = leaders
    for k in np.flatnonzero(delta):
        one = empty.copy()
        one[k] = True
        spec["units"][str(k)] = {
            "real": pair(one),
            "matched": [
                pair(priority(one, dims, group, int(k) * shams + 200 + j))
                for j in range(shams)
            ],
        }
    return np.stack(bank), spec


def effects(z, spec):
    # logit contrast for the correct relative to the counterfactual label
    def two(ids):
        ablated, restored = ids
        return np.stack(
            (z[:, spec["full"]] - z[:, ablated], z[:, restored] - z[:, spec["donor"]]),
            axis=1,
        )

    def evaluate(e):
        raw = two(e["real"])
        control = np.mean([two(ids) for ids in e["matched"]], axis=0)
        return {
            "raw": raw.mean(0).tolist(),
            "control": control.mean(0).tolist(),
            "net": (raw - control).mean(0).tolist(),
        }

    return {
        label: {k: evaluate(e) for k, e in spec[label].items()}
        for label in ("sets", "units")
    }


def grid():
    for j, t in enumerate(LENGTHS):
        for k, (density, prefix) in enumerate(SCENARIOS):
            idx = f"grid-{j}-{k}"
            x = (
                np.random.default_rng(seed(idx, "inputs"))
                .integers(200, 5000, size=t)
                .tolist()
            )
            donor = x.copy()
            donor[round(t * prefix)] += 1
            yield idx, {"x": x, "d": donor, "a": 87, "b": 116}, density, prefix
