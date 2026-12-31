"""Read-only shortlist diagnostics. No new model queries, selection or timing."""

import hashlib
import json
from pathlib import Path
import numpy as np


def read(f):
    return json.loads(f.read_bytes())


def audit(folder):
    if not __debug__:
        raise RuntimeError("Run this check with assertions enabled")
    report = folder / "registered_results.json"
    if (folder / "summary/registered_results.json").is_file():
        report = folder / "summary/registered_results.json"
    records = folder / "records"
    if not (records / "transfers.json").is_file():
        records = folder / "mirror/records"
    panels = read(report)
    manifest = records / "transfers.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != panels["transfer"]:
        raise ValueError("Transfer manifest differs from the summary")
    index = read(manifest)

    def checked(path):
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != index[path.relative_to(records).as_posix()]
        ):
            raise ValueError("Changed input: " + path.name)
        return path

    results = {}
    for tag, row in panels["stages"].items():
        if not tag.endswith("bfloat16"):
            continue
        stats = []
        for i in range(2, 26):
            g = records / tag / f"arc-{i:02}"
            meta = read(checked(g / "case.json"))
            obs = read(checked(g / "review.json"))
            inter = read(checked(g / "interventions.json"))["sets"]

            def ranking(values, targets):
                return np.argsort(
                    ((values.astype("float64") - targets[:, None]) ** 2).mean(axis=0),
                    kind="stable",
                )

            with np.load(checked(g / "reference.npz"), allow_pickle=False) as ref:
                truth = ref["truth"]
                targets = ref["targets"].astype("float64")
                gold = ranking(truth, targets)
            with np.load(
                checked(g / ("arm-%d.npz" % meta["order"].index("verify16"))),
                allow_pickle=False,
            ) as fix:
                batch = ranking(fix["values"], targets)
                k = int(1 + max(np.argsort(batch)[gold[:10]]))
                assert np.array_equal(fix["shortlist"], sorted(batch[:16]))
                assert np.array_equal(fix["rescored"], truth[:, fix["shortlist"]])
                assert bool(k <= 16) == obs["arms"]["verify16"]["top10"]
            with np.load(checked(g / "heldout.npz"), allow_pickle=False) as held:
                indices = [inter[m]["real"][1] for m in ("replay", "verify16")]
                preds = held["predictions"][:, indices]
                f = held["full"][:, 0]
                disagreements = int((preds[:, 0] != preds[:, 1]).sum())
                assert (preds == f[:, None]).sum(axis=0).tolist() == [
                    obs["arms"][m]["consensus_agrees"] for m in ("replay", "verify16")
                ]
                diff = int(
                    (
                        held["interventions"][indices[0]]
                        != held["interventions"][indices[1]]
                    ).sum()
                )
            stats.append(
                dict(
                    group=g.name,
                    min_depth=k,
                    disagree=disagreements,
                    flips=diff,
                    single=obs["arms"]["native"]["charged"],
                    replay=obs["arms"]["replay"]["charged"],
                )
            )
        result = dict(
            groups=stats,
            coverage={
                str(n): sum(t["min_depth"] <= n for t in stats)
                for n in (16, 32, 64, 128, 256)
            },
            max_depth=max(t["min_depth"] for t in stats),
            predictions_differ=sum(t["disagree"] for t in stats),
            sites=sum(t["flips"] for t in stats),
            timing_wins=sum(t["single"] > t["replay"] for t in stats),
        )
        results[tag] = result
        print(tag, {k: v for k, v in result.items() if k != "groups"})
        compare = row["arc"]["paired"]["native"]["seconds_saved"]
        assert result["predictions_differ"] == 1 and result["timing_wins"] == 24
        assert (list(result["coverage"].values()), result["max_depth"]) == (
            ([19, 23, 24, 24, 24], 45)
            if tag.startswith("Qwen3")
            else ([18, 22, 22, 23, 24], 137)
        )
        assert np.isclose(
            compare["mean"], np.mean([t["single"] - t["replay"] for t in stats])
        )
        print("native minus replay", compare)
    assert len(results) == 2
    return results


if __name__ == "__main__":
    import sys

    result = audit(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )
