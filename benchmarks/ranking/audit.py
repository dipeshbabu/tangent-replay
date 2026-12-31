"""CPU-only reconstruction. Timed selection may not read the reference arrays."""

import numpy as np

from design import (
    ATOL,
    BASE,
    RESTORE,
    digest,
    profiles,
    read,
    require,
    same_result,
    seed,
    spec,
)
from policy import decide


def check_proposals(bank, group, ranking):
    # Independent reconstruction using the frozen seed and recorded ranking.
    rng = np.random.default_rng(seed("spot-1", group["id"]))
    width = bank.shape[1]
    k = max(1, round(width * spec(group)[2]))
    if ranking is not None:
        require(ranking.shape == (width,), "ranking length")
        order_by_score = np.lexsort((np.arange(width), -abs(ranking)))
    used = set()
    for attempt in range(100000):
        if ranking is None or (attempt and attempt % 4 == 0):
            indices = rng.choice(width, k, replace=False)
        else:
            indices = order_by_score[:k].copy()
            if attempt:
                edits = min(width - k, (k + 3) // 4)
                add = rng.choice(order_by_score[k:], edits, replace=False)
                remove = rng.choice(k, edits, replace=False)
                indices[remove] = add
        key = tuple(sorted(map(int, indices)))
        if key in used:
            continue
        same(np.flatnonzero(bank[len(used)]), key, "candidate regeneration")
        used.add(key)
        if len(used) == len(bank):
            return
    raise ValueError("incomplete proposal reproduction")


def order(scores, t):
    return np.lexsort(
        (
            np.arange(scores.shape[1]),
            np.square(scores.astype("float64") - t[:, None]).sum(0),
        )
    )


def signature(masks, top):
    return masks[top[:10]].sum(axis=0) >= 8


def finite(a):
    require(np.isfinite(a).all(), "invalid saved array")


def same(a, b, reason):
    require(np.array_equal(a, b), reason)


def vectors(a, b):
    require(a.shape == b.shape and a.ndim == 2, "logit dimension")
    finite(a)
    finite(b)
    delta = a.astype(float) - b
    norm = max(
        float(
            np.max(
                np.linalg.norm(delta, ord=p, axis=1)
                / np.maximum(1, np.linalg.norm(b.astype(float), ord=p, axis=1))
            )
        )
        for p in (np.inf, 2)
    )
    return norm, bool(np.array_equal(a.argmax(1), b.argmax(1)))


def load_np(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def audit_arm(item, raw, ref, group, policy, model, checks):
    count, limit, density = spec(group)
    name = item["profile"]
    meta = item["clock"]
    if name == "policy":
        dec = item["decision"]
        recomputed = decide(
            model, group["shape"], dec["free_bytes"], dec["reserved"], policy
        )
        require(
            all(same_result(dec[k], v) for k, v in recomputed.items()),
            "policy mismatch",
        )
        name = {"native": "single", "replay": "replay128"}[dec["route"]]
    method, batch, graph, k = profiles(name)
    if checks:
        require(
            (meta["arm"]["method"], meta["arm"]["batch"], meta["arm"]["graph"])
            == (method, batch, graph),
            "profile changed",
        )
        require(
            meta["deadline"] == limit and meta["verify_k"] == k,
            "deadline or k mismatch",
        )
    masks = raw["masks"]
    n = len(masks)
    t = ref["targets"].astype(float)
    v = raw["values"]
    q = ref["canonical"][:, :n]
    require(v.shape == q.shape == (len(group["discovery"]), n), "score dimensions")
    require(
        n == meta["masks"]
        and n > 0
        and (n == count or limit and n < count and n % 128 == 0),
        "workload",
    )
    require(
        masks.dtype == bool and len(np.unique(masks, axis=0)) == n, "mask uniqueness"
    )
    require(
        (masks.sum(1) == max(1, round(masks.shape[1] * density))).all(),
        "mask retention",
    )
    same(masks, ref["masks"][:n], "mask prefix")
    same(raw["targets"], t, "targets")
    finite(v)
    finite(q)
    finite(t)
    truth = order(q, t)
    initial = order(v, t)
    rank = initial
    screen = None
    correction_error = 0.0
    if k:
        selected = np.sort(initial[:k])
        same(raw["shortlist"], selected, "screen drift")
        y = raw["rescored"]
        finite(y)
        require(y.shape == (len(t), k), "missing shortlist values")
        rank = selected[order(y, t)]
        correction_error = float(abs(q[:, selected].astype(float) - y).max())
        screen = bool(set(truth[:10]) <= set(selected))
    else:
        require("shortlist" not in raw and "rescored" not in raw, "unexpected rescore")
    win = int(raw["winner"])
    require(win == rank[0], "wrong selected mask")
    require(meta["checked"] == 1, "winner check")
    err = float(abs(q.astype(float) - v).max())
    scaled, argmax = vectors(raw["chosen_vectors"], ref[f"v{win}"])
    s = item["seconds"]
    charge = item.get("decision_seconds", 0)
    require(0 <= charge and abs(s - meta["seconds"] - charge) < 1e-6, "decision time")
    require(
        0 < s <= item["outer_seconds"] + 0.01 and all(a >= 0 for a in meta["chunks"]),
        "clock boundary",
    )
    require(
        sum(meta["chunks"])
        + meta["setup"]
        + meta["selection_seconds"]
        + meta["validation"]
        + meta["cleanup"]
        <= meta["seconds"] + 0.001,
        "time accounting",
    )
    require(
        meta["overrun"] == bool(limit and meta["seconds"] > limit)
        and meta["reached_cap"] == bool(limit and n == count),
        "clock flags",
    )
    resource = (limit is None or s <= limit) and meta.get("restoration", 0) <= RESTORE
    if checks:
        require(
            meta["peak_reserved"] >= meta["peak_allocated"] >= meta["resident"] > 0,
            "allocator",
        )
    verified = bool(correction_error <= ATOL and scaled <= ATOL and argmax)
    winner = bool(win == truth[0])
    top10 = set(rank[:10]) == set(truth[:10])
    component = signature(masks, rank)
    target = signature(masks, truth)
    result = {
        "seconds": s,
        "count": n,
        "peak": meta.get("peak_reserved"),
        "resource_ok": bool(resource),
        "winner": win,
        "expected": int(truth[0]),
        "winner_ok": winner,
        "verified_ok": verified,
        "max_error": err,
        "vector_error": scaled,
        "screen_recall": screen,
        "correction_error": correction_error,
        "bank_ok": bool(resource and winner and verified and err <= ATOL),
        "top10": top10,
        "raw_top10": set(initial[:10]) == set(truth[:10]),
        "component_flips": int((component != target).sum()),
        "component_count": int(component.sum()),
        "replacements": len(set(truth[:10]) - set(rank[:10])),
    }
    if item["decision"] is not None:
        result["route"] = item["decision"]["route"]
        result["forecast_ratio"] = item["decision"]["predicted_ratio"]
        result["admitted_replay"] = item["decision"]["admitted"]["replay"]
    if group["test"]:
        labels = np.array([r["a"] for r in group["test"]])
        full = ref["full"]
        finite(full)
        require(len(full) == len(labels) and full.ndim == 2, "full test count")
        for tag, mask in (
            ("chosen", masks[win]),
            ("ideal", masks[truth[0]]),
            ("consensus", component),
            ("ideal_consensus", target),
        ):
            matches = np.flatnonzero((ref["test_masks"] == mask).all(axis=1))
            require(len(matches) == 1, "missing held-out circuit")
            z = ref["test_" + str(matches[0])]
            finite(z)
            require(z.shape == full.shape, "test coverage")
            result[tag] = z.argmax(1).tolist()
        a = np.array(result["chosen"])
        result.update(
            fidelity=float((a == full.argmax(1)).mean()),
            accuracy=float((a == labels).mean()),
            full_accuracy=float((full.argmax(1) == labels).mean()),
            test_count=len(a),
            winner_disagreements=int((a != result["ideal"]).sum()),
            consensus_disagreements=int(
                (np.array(result["consensus"]) != result["ideal_consensus"]).sum()
            ),
        )
    return result


def audit_case(folder, model, group, names, checks=True):
    manifest = read(folder / "seal.json")
    expected = {"case.json", "reference.npz"} | {
        f"arm-{i}.{ext}" for i in range(len(names)) for ext in ("json", "npz")
    }
    require(
        set(manifest) == expected and not (folder / "failure.json").exists(),
        "case inventory",
    )
    for name, h in manifest.items():
        require(
            "/" not in name
            and "\\" not in name
            and name not in (".", "..")
            and digest(folder / name) == h,
            "case file drift",
        )
    case = read(folder / "case.json")
    require(
        case["state"] == "collected"
        and case["input"] == group
        and case["order"] == names,
        "group or order",
    )
    ref = load_np(folder / "reference.npz")
    require(len(ref["masks"]) == ref["canonical"].shape[1], "reference shape")
    policy = read(BASE / "policy.json")
    report = {}
    ranks = []
    for i, name in enumerate(names):
        item = read(folder / f"arm-{i}.json")
        require(item["profile"] == name, "missing method")
        raw = load_np(folder / f"arm-{i}.npz")
        if checks:
            require((name == "policy") == bool(item["decision"]), "missing decision")
        if group["phase"] != "grid":
            finite(raw["ranking"])
            ranks.append(raw["ranking"])
        report[name] = audit_arm(item, raw, ref, group, policy, model, checks)
    require(
        sum(r["seconds"] for r in report.values()) + case["reference_seconds"]
        <= case["external_seconds"] + 0.01,
        "external clock",
    )
    require(
        len(ref["masks"]) == max(r["count"] for r in report.values()),
        "missing canonical",
    )
    for r in ranks[1:]:
        same(r, ranks[0], "ranking differs between arms")
    if checks:
        expected_width = {"Qwen3-1.7B-Base": 476, "phi-2": 1056}[model]
        require(ref["masks"].shape[1] == expected_width, "wrong checkpoint width")
    check_proposals(ref["masks"], group, ranks[0] if ranks else None)
    return report
