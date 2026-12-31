"""Independent, NumPy-only verification. No inference from incomplete cells."""

import json
from pathlib import Path

import numpy as np


def check(ok, why):
    if not ok:
        raise ValueError(why)


def ranks(arr):
    _u, inv, n = np.unique(arr, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n + 1) / 2)[inv]


def metrics(bank, ref, i, meta):
    masks = bank["masks"]
    n = len(masks)
    check(
        n == meta["masks"] and n > 0 and np.array_equal(ref["masks"][:n], masks),
        "candidate bank mismatch",
    )
    check(len(np.unique(masks, axis=0)) == n, "duplicate masks")
    check(np.array_equal(ref["targets"], bank["targets"]), "target mismatch")
    t = ref["targets"].astype(np.float64)
    native = ref["canonical"][:, :n].astype(np.float64)
    actual = bank["values"].astype(np.float64)
    check(native.shape == actual.shape == (len(t), n), "contrast dimension mismatch")
    check(np.isfinite(native).all() and np.isfinite(actual).all(), "nonfinite score")
    losses = [
        np.sum(np.square(z - t[:, None]), axis=0, dtype=np.float64)
        for z in (native, actual)
    ]
    truth, got = [np.lexsort((np.arange(n), loss)) for loss in losses]
    error = float(abs(native - actual).max())
    winner = int(bank["winner"])
    selected = got[0]
    expected = truth[0]
    if "short" in bank:
        idx = bank["short"]
        check(np.array_equal(got[: len(idx)], idx), "shortlist mismatch")
        check(np.isfinite(bank["confidence"]).all(), "nonfinite selection")
        selected = idx[
            np.lexsort(
                (
                    idx,
                    losses[1][idx],
                    -bank["confidence"].mean(0),
                    -bank["votes"].sum(0),
                )
            )[0]
        ]
        reference_short = truth[: len(idx)]
        v = ref[f"votes{i}"]
        conf = ref[f"confidence{i}"]
        expected = reference_short[
            np.lexsort(
                (reference_short, losses[0][reference_short], -conf.mean(0), -v.sum(0))
            )[0]
        ]
        check(int(ref[f"selected{i}"]) == expected, "native shortlist mismatch")
    check(selected == winner, "selected mask mismatch")
    y = bank["chosen_vectors"].astype(np.float64)
    z = ref[f"vector{i}"].astype(np.float64)
    check(
        y.shape == z.shape and np.isfinite(y).all() and np.isfinite(z).all(),
        "logit coverage",
    )
    if "full" in ref:
        y = np.concatenate((y, ref[f"actual_test{i}"].astype(np.float64)))
        z = np.concatenate((z, ref[f"test{i}"].astype(np.float64)))
        check(
            y.shape == z.shape and np.isfinite(y).all() and np.isfinite(z).all(),
            "test logits differ in shape or contain invalid values",
        )
    delta = y - z
    scale = max(
        float(
            np.max(
                np.linalg.norm(delta, ord=p, axis=1)
                / np.maximum(1, np.linalg.norm(z, ord=p, axis=1))
            )
        )
        for p in (np.inf, 2)
    )
    argmax = np.array_equal(y.argmax(axis=1), z.argmax(axis=1))
    stable = bool(winner == expected)
    corr = (
        float(np.corrcoef(*[ranks(s) for s in losses])[0, 1])
        if n > 1 and all(np.ptp(s) > 0 for s in losses)
        else None
    )
    m = {
        "candidate_count": n,
        "absolute": error,
        "scaled_contrast": float(
            np.max(abs(native - actual) / np.maximum(1, abs(native)))
        ),
        "scaled_vector": scale,
        "top1": bool(argmax),
        "winner_match": stable,
        "spearman": corr,
        "top10": len(set(truth[:10]) & set(got[:10])),
        "top100": len(set(truth[:100]) & set(got[:100])),
        "tolerance": {
            str(e): bool(error <= e and scale <= e and argmax)
            for e in [1e-5, 1e-4, 1e-3, 1e-2]
        },
        "winner": winner,
        "native_winner": int(expected),
        "clock": meta["seconds"],
        "within_budget": not meta["overrun"],
        "restored": meta.get("restoration", 0) <= 16 * 2**20,
    }
    if meta["deadline"] is not None:
        check(
            meta["overrun"] == (meta["seconds"] > meta["deadline"]),
            "deadline accounting error",
        )
    check(0 <= sum(meta["chunks"]) <= meta["seconds"] + 1e-5, "clock mismatch")
    m["qualified"] = bool(
        m["tolerance"]["0.0001"] and stable and m["within_budget"] and m["restored"]
    )
    if "full" in ref:
        f = ref["full"]
        y = ref[f"test{i}"]
        check(
            y.shape == f.shape and np.isfinite(y).all() and np.isfinite(f).all(),
            "heldout coverage",
        )
        m.update(
            test_size=len(y),
            agreement=int((y.argmax(1) == f.argmax(1)).sum()),
            accuracy=int((y.argmax(1) == ref["labels"]).sum()),
            full_accuracy=int((f.argmax(1) == ref["labels"]).sum()),
        )
    return m


def read_case(path):
    log = json.loads((path / "case.json").read_bytes())
    check(log["state"] == "closed", "open case")
    report = []
    with np.load(path / "reference.npz", allow_pickle=False) as f:
        ref = {k: f[k] for k in f.files}
    for j, item in enumerate(log["requests"]):
        if "error" in item:
            report.append(
                {
                    "qualified": False,
                    "error": item["error"],
                    "name": item["name"],
                    "clock": item["seconds"],
                }
            )
            continue
        with np.load(path / f"arm-{j}.npz", allow_pickle=False) as data:
            verified = metrics(data, ref, j, item)
            report.append(dict(name=item["name"], **verified))
    return report


def audit(root):
    cases = {}
    for path in sorted(root.rglob("case.json")):
        d = json.loads(path.read_bytes())
        name = path.parent.relative_to(root).as_posix()
        cases[name] = (
            read_case(path.parent) if d["state"] == "closed" else {"state": d["state"]}
        )
    return cases


if __name__ == "__main__":
    import sys

    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
