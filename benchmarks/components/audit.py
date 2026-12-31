"""Pure CPU recomputation. Reference arrays are collected only after all methods finish."""

from pathlib import Path

import numpy as np

from design import (
    LAYOUT,
    TOL,
    N,
    check,
    effects,
    interventions,
    methods,
    profile,
    rank,
    read,
    seed,
    sha,
)


def load(f):
    with np.load(f, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def same(a, b, label):
    check(np.array_equal(a, b), label)


def bank_regen(scores, count, frac, nonce):
    width = len(scores)
    k = max(1, round(width * frac))
    rng = np.random.default_rng(nonce)
    idx = np.lexsort((np.arange(width), -abs(scores)))
    bank = []
    used = set()
    for i in range(100000):
        if i == 0:
            parts = idx[:k]
        elif i % 4 == 0:
            parts = rng.choice(width, k, replace=False)
        else:
            q = min(width - k, (k + 3) // 4)
            new = rng.choice(idx[k:], q, replace=False)
            parts = idx[:k].copy()
            parts[rng.choice(k, q, replace=False)] = new
        key = tuple(sorted(int(s) for s in parts))
        if key in used:
            continue
        used.add(key)
        b = np.zeros(width, bool)
        b[parts] = True
        bank.append(b)
        if len(bank) == count:
            return np.stack(bank)
    raise ValueError("incomplete bank")


def scorecheck(a, ref, mode, delta):
    n = len(a["masks"])
    same(a["masks"], ref["masks"], "mask drift")
    same(a["targets"], ref["targets"], "target drift")
    t = ref["targets"].astype(float)
    v = a["values"].astype(float)
    q = ref["truth"].astype(float)
    check(
        v.shape == q.shape == (len(t), n)
        and np.isfinite(q).all()
        and np.isfinite(v).all(),
        "bad scores",
    )
    gold = rank(q, t)
    err = float(abs(v - q).max())
    initial = rank(v, t)
    order = initial
    rechecked = 0
    corrected = 0.0
    if mode in ("verify16", "adaptive"):
        ids = a["shortlist"]
        s = a["rescored"].astype(float)
        check(
            len(ids) >= 16 and s.shape == (len(t), len(ids)) and np.isfinite(s).all(),
            "invalid shortlist",
        )
        first = sorted(initial[:16])
        check(all(k in ids for k in first), "missing initial checks")
        expected = set(first)
        if mode == "adaptive":
            initial_loss = np.mean(
                (s[:, np.searchsorted(ids, first)] - t[:, None]) ** 2, axis=0
            )
            limit = sorted(initial_loss)[9]
            bounds = np.mean(np.maximum(abs(v - t[:, None]) - delta, 0) ** 2, axis=0)
            expected.update(np.flatnonzero(bounds <= limit))
        same(ids, sorted(expected), "shortlist gate")
        corrected = float(abs(s - q[:, ids]).max())
        order = ids[rank(s, t)]
        rechecked = len(ids)
    else:
        check("shortlist" not in a, "unexpected shortlist")
    win = int(order[0])
    check(win == int(a["winner"]), "winner mismatch")
    y = a["chosen_vectors"].astype(float)
    z = ref["v" + str(win)].astype(float)
    check(
        y.shape == z.shape
        and len(y) == len(t)
        and np.isfinite(y).all()
        and np.isfinite(z).all(),
        "vectors",
    )
    scaled = max(
        float(
            np.max(
                np.linalg.norm(y - z, ord=p, axis=1)
                / np.maximum(1, np.linalg.norm(z, ord=p, axis=1))
            )
        )
        for p in (2, np.inf)
    )
    vec = scaled <= TOL and np.array_equal(y.argmax(1), z.argmax(1))
    good = bool(win == gold[0] and vec and corrected <= TOL)
    overlap = len(set(gold[:10]) & set(order[:10]))
    l = np.square(q - t[:, None]).mean(0)
    tie = bool(
        l[win] == l[gold[0]]
        and l[order[:10]].max() <= l[np.setdiff1d(np.arange(n), order[:10])].min()
    )
    return order, {
        "maxerr": err,
        "verified_error": corrected,
        "k": rechecked,
        "vector_error": scaled,
        "winner": int(win),
        "same_winner": bool(win == gold[0]),
        "bank_ok": bool(good and err <= TOL),
        "top10": bool(good and overlap == 10),
        "overlap": overlap,
        "ties_ok": bool(tie and vec and corrected <= TOL),
        "bound_exceeded": bool(mode == "adaptive" and err > delta),
    }


def run_audit(path, model, g, chosen, cpu_only=False):
    expected = read(path / "seal.json")
    for n, h in expected.items():
        check(Path(n).name == n and sha(path / n) == h, "altered evidence")
    case = read(path / "case.json")
    names = methods(g)
    check(
        case["group"] == g and case["order"] == names and case["state"] == "collected",
        "protocol mismatch",
    )
    ref = load(path / "reference.npz")
    dims = LAYOUT[model]
    width = dims[0] * (dims[1] + 1)
    count = 128 if g["dev"] else N
    check(
        len(ref["ranking"]) == width and np.isfinite(ref["ranking"]).all(),
        "wrong model",
    )
    same(
        ref["masks"],
        bank_regen(ref["ranking"], count, 0.2, seed("paired", g["id"])),
        "proposals",
    )
    arms = {}
    orders = {"reference": rank(ref["truth"], ref["targets"])}
    spent = 0.0
    for i, name in enumerate(names):
        a = load(path / f"arm-{i}.npz")
        info = read(path / f"arm-{i}.json")
        check(info["name"] == name, "wrong order")
        method, batch, graph = profile(name, chosen)
        c = info["clock"]
        check(
            (c["arm"]["method"], c["arm"]["batch"], c["arm"]["graph"])
            == (method, batch, graph and not cpu_only),
            "profile",
        )
        check(
            c["masks"] == count and c["checked"] == 1 and c["deadline"] is None,
            "incomplete score",
        )
        check(
            c["resource_limit"] == 16 * 2**20
            and 0 < c["seconds"] <= info["outer"] + 0.005,
            "clock",
        )
        check(
            0
            <= sum(c["chunks"])
            + c["selection_seconds"]
            + c["validation"]
            + c["setup"]
            + c["cleanup"]
            <= c["seconds"] + 0.001,
            "phase sum",
        )
        if not cpu_only:
            check(
                c["peak_reserved"] >= c["peak_allocated"] >= c["resident"] > 0,
                "allocator",
            )
        spent += c["seconds"]
        orders[name], arms[name] = scorecheck(
            a, ref, name, chosen["delta"] if chosen else 0
        )
        arms[name].update(
            seconds=c["seconds"],
            charged=c["seconds"] + case["proposal_seconds"],
            check_seconds=c["selection_seconds"],
            peak=c.get("peak_allocated"),
            reserved=c.get("peak_reserved"),
            resources=c.get("restoration", 0) <= 16 * 2**20,
        )
    result = {"arms": arms}
    if not g["dev"]:
        # The evaluator registers the rotated methods first and reference last.
        reference_order = orders.pop("reference")
        orders["reference"] = reference_order
        bank, spec = interventions(ref["masks"], orders, dims, g["id"])
        z = load(path / "heldout.npz")
        same(z["interventions"], bank, "incorrect intervention mask")
        check(read(path / "interventions.json") == spec, "control mapping")
        P = len(g["test"])
        f = z["full"]
        m = z["predictions"]
        pairs = z["answer_logits"]
        check(
            pairs.shape == (P, len(bank), 2)
            and f.shape == (P, 3)
            and m.shape == (P, len(bank)),
            "test coverage",
        )
        check(all(np.isfinite(v).all() for v in z.values()), "bad readout")
        check(z["eager_error"].max() <= TOL, "anchor")
        same(m[:, spec["full"]], f[:, 0], "all-kept top token")
        check(
            float(abs(pairs[:, spec["full"]] - f[:, 1:]).max()) <= TOL,
            "all-kept logits",
        )
        values = pairs[:, :, 0].astype(float) - pairs[:, :, 1].astype(float)
        check(np.max(abs(values - z["contrasts"])) <= 1e-5, "contrasts")
        fx = effects(values, spec)
        result["causal"] = fx
        labels = np.array([r["a"] for r in g["test"]])
        result["clean"] = {
            "correct": int((f[:, 0] == labels).sum()),
            "prefers_target": int((f[:, 1] > f[:, 2]).sum()),
            "n": P,
        }
        for k, row in arms.items():
            mask = spec["sets"][k]["real"][1]
            win = spec["sets"][k]["winner"]
            row.update(
                fidelity=int((m[:, win] == f[:, 0]).sum()),
                correct=int((m[:, win] == labels).sum()),
                size=int(bank[mask].sum()),
                selection_flips=int(
                    np.count_nonzero(
                        bank[mask] != bank[spec["sets"]["reference"]["real"][1]]
                    )
                ),
                consensus_agrees=int((m[:, mask] == f[:, 0]).sum()),
            )
    check(
        case["external"] + 0.05
        >= spent
        + case["reference_seconds"]
        + case["causal_seconds"]
        + case["charged_proposal"],
        "clock reconciliation",
    )
    return result
