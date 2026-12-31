"""Rescore saved 3090 screens under a development-calibrated bound. No timing inference."""

import json
from pathlib import Path

import numpy as np

from design import check, rank, read, sha

ROOT = Path(__file__).resolve().parents[2]
old = ROOT / "artifacts/ranking/records"
index = read(old / "transfers.json")


def verify(p):
    check(sha(p) == index[p.relative_to(old).as_posix()], "changed array")
    return p


def screen(d):
    c = read(verify(d / "case.json"))
    i = c["order"].index("batch64")
    with (
        np.load(verify(d / f"arm-{i}.npz"), allow_pickle=False) as a,
        np.load(verify(d / "reference.npz"), allow_pickle=False) as r,
    ):
        v = a["values"].astype(float)
        q = r["canonical"].astype(float)
        check(np.array_equal(a["masks"], r["masks"]), "bank")
        y = r["targets"].astype(float)
        return v, q, y


def main():
    result = {}
    for folder in sorted(f for f in old.iterdir() if f.is_dir()):
        dev = sorted(folder.glob("dev-*"))
        check(len(dev) == 4, "four development groups")
        delta = max(float(np.max(abs(a - b))) for a, b, _ in map(screen, dev))
        rows = []
        for group in sorted(folder.glob("fixed-*")):
            v, q, t = screen(group)
            initial = rank(v, t)[:16]
            loss = np.mean((q - t[:, None]) ** 2, axis=0)
            cutoff = np.sort(loss[initial])[9]
            lo = np.mean(np.maximum(0, abs(v - t[:, None]) - delta) ** 2, 0)
            candidate = np.union1d(initial, np.flatnonzero(lo <= cutoff))
            truth = set(rank(q, t)[:10])
            rows.append(
                {
                    "group": group.name,
                    "depth": len(candidate),
                    "bound_ok": bool(abs(q - v).max() <= delta),
                    "fixed": truth <= set(initial),
                    "adaptive": truth <= set(candidate),
                }
            )
        check(len(rows) == 32, "full panel")
        result[folder.name] = {
            "delta": delta,
            "fixed": sum(r["fixed"] for r in rows),
            "adaptive": sum(r["adaptive"] for r in rows),
            "mean_depth": float(np.mean([r["depth"] for r in rows])),
            "violations": sum(not r["bound_ok"] for r in rows),
            "rows": rows,
        }
        print(
            folder.name,
            {k: v for k, v in result[folder.name].items() if k != "rows"},
            flush=True,
        )
    (ROOT / "artifacts/components/retrospective.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
