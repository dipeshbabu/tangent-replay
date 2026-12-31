"""Read-only audit of held-out ARC intervention reports."""

import json
from pathlib import Path
import sys
import hashlib
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def report_effects(a):
    # Mean over questions, prior to and after subtracting the four controls.
    v = a["answers"].astype(float)
    assert v.shape == (4, 12, 2)
    z = v[..., 0] - v[..., 1]
    means = np.array(
        [
            [(z[:, 0] - z[:, j]).mean(), (z[:, j + 1] - z[:, 1]).mean()]
            for j in range(2, 12, 2)
        ]
    )
    adjusted = means[0] - means[1:].mean(0)
    np.testing.assert_allclose(adjusted, a["net"].mean(0), rtol=0, atol=1e-12)
    return means[0], adjusted


def ranking(a, name):
    v = a["truth" if name == "gold" else "values"].astype(float)
    target = a["targets"].astype(float)[:, None]
    order = np.argsort(np.square(v - target).mean(0), kind="stable")
    if name.startswith("fix") or name == "adaptive":
        ids = a["shortlist"]
        if name.startswith("fix"):
            assert np.array_equal(ids, np.sort(order[: int(name[3:5])]))
        order = ids[
            np.argsort(
                np.square(a["rescored"].astype(float) - target).mean(0), kind="stable"
            )
        ]
    keep = a["masks"][order[:10]].sum(0) >= 8
    np.testing.assert_array_equal(a["sites"][3], keep)
    return order[:10], keep


def main(home):
    summaries = (
        read(home / "summary/registered_results.json")
        if (home / "summary").is_dir()
        else read(home / "registered_results.json")
    )
    rec = (
        home / "records"
        if (home / "records/transfers.json").is_file()
        else home / "mirror/records"
    )
    assert (
        hashlib.sha256((rec / "transfers.json").read_bytes()).hexdigest()
        == summaries["transfer"]
    )
    idx = read(rec / "transfers.json")

    def checked(p):
        assert (
            hashlib.sha256(p.read_bytes()).hexdigest()
            == idx[p.relative_to(rec).as_posix()]
        )
        return p

    answer = {}
    shared = None
    for model, stage in summaries["stages"].items():
        out = {}
        questions = []
        panel = stage["reports"]
        chosen = panel["fixed32"]
        for i in range(4, 28):
            d = rec / (model + "-reports") / f"arc-{i:02d}"
            case = read(checked(d / "case.json"))
            questions.append(
                [
                    r["id"]
                    for r in case["spec"]["group"]["discovery"]
                    + case["spec"]["group"]["test"]
                ]
            )
            extra = read(checked(d / "time.json"))["reference"]
            with np.load(checked(d / "reference.npz"), allow_pickle=False) as gold:
                raw, adj = report_effects(gold)
                top, keep = ranking(gold, "gold")
                tokens = gold["tokens"][:, 3]
            for j, k in enumerate(case["spec"]["order"]):
                result = read(checked(d / "review.json"))[k]
                stats = read(checked(d / f"{j}.json"))
                with np.load(checked(d / f"{j}.npz"), allow_pickle=False) as a:
                    x, y = report_effects(a)
                    first, mask = ranking(a, k)
                    changed = int(np.count_nonzero(tokens != a["tokens"][:, 3]))
                match = bool(
                    result["checked_effects"]
                    and result["resources"]
                    and np.max(np.abs(y - adj)) <= 1e-4
                )
                assert match == result["compatible"]
                assert (set(top) == set(first)) == result["top10"]
                vals = dict(
                    number=i - 3,
                    matched=match,
                    top10=bool(set(top) == set(first)),
                    same_winner=bool(top[0] == first[0]),
                    same_sites=bool(np.array_equal(keep, mask)),
                    same_predictions=not changed,
                    site_changes=int(np.count_nonzero(mask != keep)),
                    top_overlap=len(set(top) & set(first)),
                    signs_changed=bool(np.any(y * adj < 0)),
                    raw_changed=bool(np.max(np.abs(x - raw)) > 1.0e-4),
                    robust_flip=bool(
                        np.any((y * adj < 0) & (np.minimum(abs(y), abs(adj)) > 0.05))
                    ),
                    error=float(np.max(abs(y - adj))),
                    charged=case["proposal"] + stats["total"] + extra,
                    production=case["proposal"] + stats["total"],
                    reference=adj.tolist(),
                    estimate=y.tolist(),
                    raw_reference=raw.tolist(),
                    raw=x.tolist(),
                )
                out.setdefault(k, []).append(vals)
        if shared is not None:
            assert questions == shared
        shared = questions
        answer[model] = {}
        for method, g in out.items():
            assert len(g) == 24
            counts = {
                key: sum(t[key] for t in g)
                for key in [
                    "matched",
                    "same_winner",
                    "same_sites",
                    "same_predictions",
                    "top10",
                    "signs_changed",
                    "raw_changed",
                    "robust_flip",
                ]
            }
            counts["charged"] = 3600 * counts["matched"] / sum(t["charged"] for t in g)
            counts["production"] = (
                3600 * counts["matched"] / sum(t["production"] for t in g)
            )
            assert (
                abs(counts["charged"] - panel["methods"][method]["rate_per_hour"])
                < 1e-9
            )
            counts["site_and_effect_equivalent"] = all(
                t["same_sites"] == t["matched"] for t in g
            )
            counts["top_and_effect_equivalent"] = all(
                t["top10"] == t["matched"] for t in g
            )
            counts["same_winner_and_predictions_but_mismatch"] = sum(
                t["same_winner"] and t["same_predictions"] and not t["matched"]
                for t in g
            )
            counts["sensitivity"] = {
                str(tol): sum(t["error"] <= tol for t in g)
                for tol in (0.0001, 0.01, 0.05)
            }
            assert counts["sensitivity"] == panel["methods"][method]["sensitivity"]
            answer[model][method] = dict(summary=counts, groups=g)
        print(model, chosen, answer[model][chosen]["summary"])
        print("First group", out[chosen][0])
        print(
            "Coincidence of rankings, sites and effects",
            all(
                x["summary"]["top_and_effect_equivalent"]
                and x["summary"]["site_and_effect_equivalent"]
                for x in answer[model].values()
            ),
        )
    return answer


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    result = main(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        Path(sys.argv[2]).write_text(json.dumps(result, indent=2), encoding="utf8")
