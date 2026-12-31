"""Rebuild group decisions, timing and interventions using only saved CPU arrays."""

from pathlib import Path

import numpy as np

from audit import bank_regen, load, same, scorecheck
from design import TOL, check, rank, read, seed, sha
from plan import MARGIN, bank_for, interventions, route


def sealed(folder, review=False):
    index = read(folder / "seal.json")
    names = {p.name for p in folder.iterdir()}
    expected = set(index) | {"seal.json"}
    if review:
        expected.add("review.json")
    check(names == expected, "unexpected contents")
    for f, h in index.items():
        check(Path(f).name == f and sha(folder / f) == h, "changed evidence: " + f)


def proposal(case, folder, dims):
    sealed(folder)
    m = read(folder / "proposal.json")
    check(
        m["group"] == case["group"]
        and m["seconds"] > 0
        and sha(folder / "bank.npz") == m["bank"],
        "proposal",
    )
    z = load(folder / "bank.npz")
    check(
        z["ranking"].shape == (dims[0] * (dims[1] + 1),)
        and np.isfinite(z["ranking"]).all(),
        "ranking",
    )
    regenerated = bank_regen(
        z["ranking"], case["n"], 0.20, seed("reports", case["name"])
    )
    same(regenerated, z["masks"], "bank")
    return regenerated, m["seconds"]


def effects(a, masks, order, dims, group, prefix=""):
    keep = masks[order[:10]].sum(axis=0) >= 8
    sites = a[prefix + "sites"]
    same(sites, interventions(masks, order, dims, group["id"]), "control selection")
    same(sites[3], keep, "component count")
    same(sites[2::2], ~sites[3::2], "paired interventions")
    for layers in np.array_split(np.arange(dims[0]), 4):
        x = sites[3::2].reshape(5, dims[0], dims[1] + 1)[:, layers]
        for col in (x[:, :, :-1], x[:, :, -1:]):
            check(np.unique(col.sum(axis=(1, 2))).size == 1, "control stratum")
    n = len(group["test"])
    z = a[prefix + "answers"].astype(float)
    check(
        z.shape == (n, 12, 2)
        and np.isfinite(z).all()
        and a[prefix + "tokens"].shape == (n, 12),
        "heldout",
    )
    diff = z[:, :, 0] - z[:, :, 1]
    pairs = np.array(
        [
            [diff[:, 0] - diff[:, i], diff[:, i + 1] - diff[:, 1]]
            for i in (2, 4, 6, 8, 10)
        ]
    )
    net = (pairs[0] - pairs[1:].mean(0)).T
    check(np.allclose(net, a[prefix + "net"], rtol=0, atol=1e-12), "effect calculation")
    return net


def inspect(case, box, dims, frozen=None, policy=None, source=None, fixture=False):
    sealed(box, (box / "review.json").exists())
    c = read(box / "case.json")
    check(c["spec"] == case, "assignment")
    is_report = "group" in case
    if is_report:
        g = case["group"]
        bank, prep = proposal(case, source, dims)
    else:
        bank = bank_for(case, dims)
        prep = 0.0
    check(c["proposal"] == prep, "cost drift")
    ref = load(box / "reference.npz")
    same(ref["masks"], bank, "reference masks")
    check(
        ref["truth"].shape == (len(g["discovery"]) if is_report else 1, len(bank))
        and np.isfinite(ref["targets"]).all(),
        "reference shape",
    )
    gold = rank(ref["truth"], ref["targets"])
    verify = read(box / "time.json")
    check(verify["reference"] > 0, "reference clock")
    have = is_report
    if have:
        baseline = effects(ref, bank, gold, dims, g)
    out = {}
    elapsed = verify["reference"]
    for i, method in enumerate(case["order"]):
        m = read(box / f"{i}.json")
        chosen = route(method, case, frozen, policy, m["capacity"])
        check((m["method"], m["selected"]) == (method, chosen), "policy")
        t = m["clock"]
        check(
            t["checked"] == 1
            and t["masks"] == len(bank)
            and len(bank) == case["n"]
            and t["setup"] >= 0,
            "incomplete",
        )
        signals = sum(t[k] for k in ["setup", "selection_seconds", "validation"]) + sum(
            t["chunks"]
        )
        check(
            signals <= m["search"] + 0.005 and t["check_max"] >= 0, "kernel accounting"
        )
        check(
            all(
                m[k] >= 0 for k in ("search", "intervention", "verification", "cleanup")
            )
            and m["search"] > 0,
            "clock",
        )
        check(
            abs(
                sum(m[k] for k in ("search", "intervention", "verification", "cleanup"))
                - m["total"]
            )
            < 1e-5,
            "timing breakdown",
        )
        check((m["verification"] > 0) == have, "missing intervention check")
        elapsed += m["total"]
        if not fixture:
            check(
                m["reserved"] >= m["allocated"] >= m["base"] > 0,
                "GPU memory accounting",
            )
        a = load(box / f"{i}.npz")
        order, v = scorecheck(a, ref, chosen, frozen["delta"] if frozen else 0.0)
        resources = m.get("remaining", 0) <= MARGIN
        check(
            t["verify_k"]
            == (
                int(chosen[3:5])
                if chosen.startswith("fix")
                else (16 if chosen == "adaptive" else 0)
            ),
            "requested depth",
        )
        v.update(
            method=chosen,
            search=m["search"] + prep,
            production=m["total"] + prep,
            reference=verify["reference"],
            total=m["total"] + prep + verify["reference"],
            verification=m["verification"],
            intervention=m["intervention"],
            cleanup=m["cleanup"],
            resources=bool(resources),
            peak=m.get("reserved", 0),
            ok=bool(v["top10"] and v["bank_ok"] and resources),
        )
        if have:
            x = effects(a, bank, order, dims, g)
            y = effects(a, bank, order, dims, g, "check_")
            error = float(
                np.max(
                    abs(a["answers"].astype(float) - a["check_answers"].astype(float))
                )
            )
            verified = bool(
                error <= TOL
                and np.array_equal(a["tokens"], a["check_tokens"])
                and np.max(abs(x - y)) <= TOL
            )
            gap = x.mean(0) - baseline.mean(0)
            # Outcome equivalence is independent of ranking or component identity.
            v.update(
                checked_effects=verified,
                peak_logit_error=error,
                estimate=x.mean(0).tolist(),
                gold=baseline.mean(0).tolist(),
                gap=gap.tolist(),
                same_sites=bool(np.array_equal(a["sites"][3], ref["sites"][3])),
                changed_tokens=int(
                    np.count_nonzero(a["tokens"][:, 3] != ref["tokens"][:, 3])
                ),
                positive=int((ref["answers"][:, 0, 0] > ref["answers"][:, 0, 1]).sum()),
                compatible=bool(resources and verified and np.max(abs(gap)) <= TOL),
                direction=bool(
                    np.array_equal(np.sign(baseline.mean(0)), np.sign(x.mean(0)))
                ),
                max_prompt_error=float(np.abs(x - baseline).max()),
            )
        out[method] = v
    check(elapsed <= verify["wall"] + 0.25, "external clock")
    return out
