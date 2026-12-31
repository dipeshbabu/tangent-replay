"""Reconstruct the full record offline. Do not infer from partial transfers."""

import json
import sys
from itertools import pairwise
from pathlib import Path

from campaign import STAGES, run
from design import check, read, save, sha
from plan import MAX_HOURS
from release import verify


def audit(root):
    index = read(root / "transfers.json")
    files = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p != root / "transfers.json"
    }
    check(set(index) == files, "missing or extra file")
    for n, h in index.items():
        p = root / n
        check(
            not p.is_symlink()
            and p.resolve().is_relative_to(root.resolve())
            and sha(p) == h,
            "file changed",
        )
    claim = read(root / "claim.json")
    check(
        verify() == claim["freeze"] and claim["host"]["gpu"].endswith("RTX 3090"),
        "design or device",
    )
    events = [json.loads(x) for x in (root / "events.jsonl").read_text().splitlines()]
    check(
        claim["expires"] == claim["started"] + 3600 * MAX_HOURS
        and events[-1]["event"] == "closed"
        and events[-1]["time"] <= claim["expires"],
        "open or late",
    )
    check(
        [(x["event"], x.get("stage")) for x in events[:-1]]
        == [
            (event, i)
            for i in range(len(STAGES))
            for event in ("verify", "launch", "exit")
        ],
        "launch sequence",
    )
    check(
        all(x.get("code", 0) == 0 for x in events)
        and all(a["time"] <= b["time"] for a, b in pairwise(events)),
        "event sequence",
    )
    out = {
        "claim": claim,
        "transfer": sha(root / "transfers.json"),
        "elapsed": events[-1]["time"] - claim["started"],
        "stages": {},
    }
    for tag, stage in STAGES:
        out["stages"].setdefault(tag, {})[stage] = run(root, tag, stage)
        print("verified", tag, stage, flush=True)
    out["primary_pass"] = out["stages"]["Qwen3-1.7B-Base"]["reports"]["joint"]
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    dest = Path(sys.argv[2]).resolve()
    check(
        __debug__ and not dest.is_relative_to(root) and not dest.exists(),
        "new external destination required",
    )
    save(dest, audit(root))
