"""Post hoc diagnostics only. Never infer unmeasured times or unavailable interventions."""

import sys
from pathlib import Path

import numpy as np

from audit import load
from design import read, save, sha


def ordered(a, target):
    return np.argsort(
        ((a.astype(float) - target[:, None]) ** 2).mean(axis=0), kind="stable"
    )


def run(home):
    root = (
        home / "records"
        if (home / "records/transfers.json").is_file()
        else home / "mirror/records"
    )
    manifest = read(root / "transfers.json")
    summary = read(home / "registered_results.json")
    assert sha(root / "transfers.json") == summary["transfer"]

    def fetch(path):
        assert sha(path) == manifest[path.relative_to(root).as_posix()]
        return load(path) if path.suffix == ".npz" else read(path)

    result = {}
    for tag, run in summary["stages"].items():
        p = root / tag
        out = {}
        for task in ["arc", "agreement"]:
            details = []
            for i in range(2, 26):
                d = p / f"{task}-{i:02}"
                case = fetch(d / "case.json")
                old = fetch(d / "review.json")
                a = fetch(d / f"arm-{case['order'].index('verify16')}.npz")
                ref = fetch(d / "reference.npz")
                assert np.array_equal(ref["masks"], a["masks"])
                t = ref["targets"].astype(float)
                gold = ordered(ref["truth"], t)
                order = ordered(a["values"], t)
                keep = ref["masks"][gold[:10]].sum(0) >= 8
                data = fetch(d / "interventions.json")
                z = fetch(d / "heldout.npz")
                row = {
                    "id": case["group"]["id"],
                    "depth": int(1 + np.argsort(order)[gold[:10]].max()),
                }
                for n in (16, 32, 64, 128, 256):
                    shortlist = np.sort(order[:n])
                    best = shortlist[ordered(ref["truth"][:, shortlist], t)[:10]]
                    same = set(best) == set(gold[:10])
                    assert same == (row["depth"] <= n)
                    wanted = ref["masks"][best].sum(0) >= 8
                    measured = [
                        k
                        for k, v in data["sets"].items()
                        if np.array_equal(z["interventions"][v["real"][1]], wanted)
                    ]
                    net = None
                    if measured:
                        known = old["causal"]["sets"]
                        net = (
                            np.array(known[measured[0]]["net"])
                            - known["reference"]["net"]
                        ).tolist()
                        assert all(
                            np.allclose(
                                known[m]["net"],
                                known[measured[0]]["net"],
                                atol=1e-10,
                                rtol=0,
                            )
                            for m in measured
                        )
                    row[str(n)] = {
                        "exact": same,
                        "winner": bool(best[0] == gold[0]),
                        "sites": int((wanted != keep).sum()),
                        "net_error": net,
                    }
                details.append(row)
            counts = {}
            for k in ("16", "32", "64", "128", "256"):
                v = [q[k] for q in details]
                counts[k] = {
                    "exact": sum(x["exact"] for x in v),
                    "winner": sum(x["winner"] for x in v),
                    "same_components": sum(x["sites"] == 0 for x in v),
                    "unknown_effect": sum(x["net_error"] is None for x in v),
                    "changed_effect": sum(
                        x["net_error"] is not None
                        and max(map(abs, x["net_error"])) > 1e-4
                        for x in v
                    ),
                }
            out[task] = {"counts": counts, "rows": details}
            print(tag, task, counts["32"])
        if "grid" in run:
            cal = [x for d in sorted(p.glob("cal-*/review.json")) for x in fetch(d)]
            grid = run["grid"]
            cost = sum(r["seconds"] for r in cal)
            out["policy"] = {
                "calibration_seconds": cost,
                "calibration_runs": len(cal),
                "learned_pass": grid["learned"]["qualified"],
            }
            for alternative in ("single", "length"):
                gap = grid[alternative]["seconds"] - grid["learned"]["seconds"]
                out["policy"][alternative] = {
                    "gross_seconds_saved": gap,
                    "one_sweep_net_saving": gap - cost,
                    "arithmetic_crossover_sweeps": int(cost // gap) + 1
                    if gap > 0
                    else None,
                    "qualified_both": grid["learned"]["qualified"]
                    == grid[alternative]["qualified"]
                    == 24,
                }
            print(tag, out["policy"])
        result[tag] = out
    return result


if __name__ == "__main__":
    x = run(Path(sys.argv[1]))
    save(Path(sys.argv[2]), x)
