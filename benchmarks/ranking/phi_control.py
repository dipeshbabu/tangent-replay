"""Additional descriptive control. Keep timing repetitions separate from independent groups."""

import json

import numpy as np

from retrospective import OUT, PRIOR, check, compare, digest, load

name = "baseline-phi-2-float32"
loc = PRIOR / "transfers" / name
closure = load(PRIOR / "closure.json")
check(digest(loc / "source.json") == closure["runs"][name]["source_sha256"], "manifest")
files = load(loc / "source.json")


def verify(p):
    check(digest(p) == files[p.relative_to(loc).as_posix()], "corrupt input")
    return p


rows = []
for f in sorted((loc / "records" / name).glob("fixed-*")):
    c = load(verify(f / "case.json"))
    with np.load(verify(f / "reference.npz"), allow_pickle=False) as ref:
        truth = ref["canonical"]
        t = ref["targets"]
        masks = ref["masks"]
    for i, r in enumerate(c["requests"]):
        if r["name"] != "native-64":
            continue
        with np.load(verify(f / f"arm-{i}.npz"), allow_pickle=False) as data:
            check(
                np.array_equal(data["masks"], masks)
                and np.array_equal(data["targets"], t),
                "mismatch",
            )
            rows.append({"id": f.name, **compare(data["values"], truth, t, masks)})
check(
    len(rows) == 12 and len({r["id"].rsplit("-", 1)[0] for r in rows}) == 4,
    "incomplete control",
)
summary = {
    k: sum(int(r[k]) for r in rows)
    for k in [
        "same_winner",
        "same_top10",
        "same_top100",
        "verified16",
        "components_changed",
        "separated_at_observed_max",
    ]
}
summary["bank_contrast_pass"] = sum(r["max_error"] <= 1e-4 for r in rows)
print(summary)
(OUT / "phi_control.json").write_text(
    json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n", encoding="utf8"
)
