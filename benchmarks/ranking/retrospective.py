"""Read-only reconstruction of the original 48 matched searches, with no new model calls."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "artifacts/transfer"
OUT = ROOT / "artifacts/ranking"


def load(f):
    return json.loads(f.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def ordering(z, t):
    error = np.asarray(z, dtype=np.float64) - t[:, None]
    check(np.isfinite(error).all(), "nonfinite contrasts")
    return np.argsort((error**2).mean(0), kind="stable")


def membership(bank, order):
    return set(np.flatnonzero(bank[order[:10]].sum(0) >= 8))


def compare(z, truth, t, masks):
    exact = ordering(truth, t)
    got = ordering(z, t)
    want = set(exact[:10])
    err = np.abs(truth.astype(float) - z)
    gap = np.abs(truth.astype(float) - t[:, None])

    def cert(b):
        high = ((gap + b) ** 2).mean(0)
        low = (np.maximum(gap - b, 0) ** 2).mean(0)
        return bool(high[exact[0]] < low[exact[1:]].min())

    row = {
        "same_winner": bool(exact[0] == got[0]),
        "max_error": float(err.max()),
        "same_top10": set(got[:10]) == want,
        "top10_replaced": len(want - set(got[:10])),
        "same_top100": set(got[:100]) == set(exact[:100]),
        "components_changed": len(membership(masks, got) ^ membership(masks, exact)),
        "separated_at_tolerance": cert(1e-4),
        "separated_at_observed_max": cert(err.max()),
    }
    for k in (10, 16, 32, 64):
        # Shortlist-only simulation with the stored same-precision single-mask scores.
        chosen = sorted(got[:k])
        reranked = np.asarray(chosen)[ordering(truth[:, chosen], t)]
        row[f"verified{k}"] = set(reranked[:10]) == want
        row[f"winner{k}"] = bool(reranked[0] == exact[0])
    return row


def recover():
    closure = load(PRIOR / "closure.json")
    check(closure["all_transfers_verified"], "open transfer")
    result = []
    for name, entry in sorted(closure["runs"].items()):
        if not name.startswith("architecture-"):
            continue
        location = PRIOR / "transfers" / name
        src = location / "source.json"
        check(digest(src) == entry["source_sha256"], "source manifest")
        manifest = load(src)

        def verified(file, manifest=manifest, location=location):
            check(
                digest(file) == manifest[file.relative_to(location).as_posix()],
                str(file),
            )
            return file

        for folder in sorted((location / "records" / name).glob("fixed-*")):
            case = load(verified(folder / "case.json"))
            check(case["state"] == "closed" and case["assigned"] == 256, "coverage")
            with np.load(verified(folder / "reference.npz"), allow_pickle=False) as f:
                truth, t, masks = f["canonical"], f["targets"], f["masks"]
            check(
                truth.shape == (2, 256) and len(np.unique(masks, axis=0)) == 256,
                "shape",
            )
            batches = []
            replay = []
            for j, m in enumerate(case["requests"]):
                if m["name"] not in ("native-8", "graph-8", "replay-128"):
                    continue
                with np.load(
                    verified(folder / f"arm-{j}.npz"), allow_pickle=False
                ) as f:
                    check(
                        np.array_equal(f["masks"], masks)
                        and np.array_equal(f["targets"], t),
                        "unpaired",
                    )
                    z = f["values"]
                    check(int(f["winner"]) == ordering(z, t)[0], "recorded winner")
                    if m["name"].startswith("replay"):
                        replay.append(np.array_equal(z, truth))
                    else:
                        batches.append(compare(z, truth, t, masks))
            check(len(batches) == 1 and replay == [True], "expected paired replay")
            result.append(
                dict(
                    run=name,
                    case=folder.name,
                    precision=name.split("-")[-1],
                    **batches[0],
                )
            )
    check(
        len(result) == 48 and len({r["run"] for r in result}) == 12,
        "incomplete reconstruction",
    )
    summary = {}
    for precision in ("all", "float32", "float16", "bfloat16"):
        subset = [
            r for r in result if precision == "all" or r["precision"] == precision
        ]
        summary[precision] = {
            "searches": len(subset),
            "score_pass": sum(r["max_error"] <= 1e-4 for r in subset),
            "changed_components_cases": sum(
                r["components_changed"] > 0 for r in subset
            ),
            "total_membership_flips": sum(r["components_changed"] for r in subset),
            **{
                k: sum(r[k] for r in subset)
                for k in subset[0]
                if type(subset[0][k]) is bool
            },
        }
    return {"summary": summary, "cases": result}


if __name__ == "__main__":
    r = recover()
    OUT.mkdir(exist_ok=True)
    (OUT / "saved_results.json").write_text(
        json.dumps(r, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(r["summary"], indent=2))
