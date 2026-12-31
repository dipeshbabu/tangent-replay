"""Pure CPU recomputation. Reference arrays are collected only after all methods finish."""

import numpy as np

from design import TOL, check, rank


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
    if mode.startswith("fix") or mode == "adaptive":
        width = int(mode[3:5]) if mode.startswith("fix") else 16
        ids = a["shortlist"]
        s = a["rescored"].astype(float)
        check(
            len(ids) >= width
            and s.shape == (len(t), len(ids))
            and np.isfinite(s).all(),
            "invalid shortlist",
        )
        first = sorted(initial[:width])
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
        "vector_ok": bool(vec),
        "winner": int(win),
        "same_winner": bool(win == gold[0]),
        "bank_ok": bool(good and err <= TOL),
        "top10": bool(good and overlap == 10),
        "overlap": overlap,
        "ties_ok": bool(tie and vec and corrected <= TOL),
        "bound_exceeded": bool(mode == "adaptive" and err > delta),
    }
