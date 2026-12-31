"""One experimental unit. Every method finishes before computing any canonical scores."""

import time
from pathlib import Path

import numpy as np
import torch

from audit import audit_case
from design import BASE, digest, profiles, read, require, seed, spec, write
from policy import decide
from work import Arm, clean, cpu, losses, native, now, reference, release, request


def save_arrays(path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def evaluate_targets(model, group, arms):
    rows = group["discovery"]
    bank = max((a["masks"] for a in arms), key=len)
    ref, _ = reference(model, rows, bank, [], [])
    winners = {int(a["winner"]) for a in arms}
    for j in sorted(winners):
        ref[f"v{j}"] = np.concatenate(
            [native(model, r, bank[[j]], full=True) for r in rows]
        )
    if not group["test"]:
        return ref
    # Compute each distinct answer once, in native single-candidate execution.
    unique = {}
    for a in arms:
        m = a["masks"]
        if "shortlist" in a:
            idx = a["shortlist"]
            order = idx[np.argsort(losses(a["rescored"], a["targets"]), kind="stable")]
        else:
            order = np.argsort(losses(a["values"], a["targets"]), kind="stable")
        canonical = np.argsort(
            losses(ref["canonical"][:, : len(m)], ref["targets"]), kind="stable"
        )
        for ranking in (order, canonical):
            for mask in [m[ranking[0]], np.count_nonzero(m[ranking[:10]], axis=0) >= 8]:
                unique[mask.tobytes()] = mask
    pool = np.stack(list(unique.values()))
    ref["test_masks"] = pool
    ref["full"] = np.stack([cpu(clean(model, r)) for r in group["test"]])
    outcomes = np.stack([native(model, r, pool, full=True) for r in group["test"]])
    for i, y in enumerate(outcomes.transpose(1, 0, 2)):
        ref["test_" + str(i)] = y
    return ref


def launch(model, tag, group, name):
    cuda = model.device.type == "cuda"
    decision = None
    charge = 0.0
    selected = name
    count, deadline, density = spec(group)
    if name == "policy":
        begin = now(cuda)
        free = int(torch.cuda.mem_get_info()[0]) if cuda else 24 * 2**30
        reserved = int(torch.cuda.memory_reserved()) if cuda else 0
        decision = decide(
            tag, group["shape"], free, reserved, read(BASE / "policy.json")
        )
        decision.update(free_bytes=free, reserved=reserved)
        require(decision["route"] != "abstain", "no safe schedule")
        selected = {"native": "single", "replay": "replay128"}[decision["route"]]
        charge = now(cuda) - begin
    method, batch, graph, k = profiles(selected)
    arm = Arm(method, batch, graph and cuda)
    arrays, clock = request(
        model,
        None,
        arm,
        group["discovery"],
        count,
        density,
        seed("spot-1", group["id"]),
        rank_count=0 if group["phase"] == "grid" else 2,
        deadline=deadline,
        verify_k=k,
    )
    return arrays, {
        "profile": name,
        "clock": clock,
        "seconds": clock["seconds"] + charge,
        "decision": decision,
        "decision_seconds": charge,
    }


@torch.no_grad()
def trial(model, tag, group, names, path, guard=lambda: None, testing=False):
    require(testing == (model.device.type == "cpu"), "wrong execution mode")
    path = Path(path)
    path.mkdir(exist_ok=False)
    start = time.perf_counter()
    case = {"input": group, "order": names, "state": "started"}
    write(path / "case.json", case)
    results = []
    cuda = not testing
    try:
        for i, name in enumerate(names):
            guard()
            case.update(current=name, started=time.time())
            write(path / "case.json", case)
            t = now(cuda)
            arrays, meta = launch(model, tag, group, name)
            meta.update(outer_seconds=now(cuda) - t)
            results.append(arrays)
            save_arrays(path / f"arm-{i}.npz", **arrays)
            write(path / f"arm-{i}.json", meta)
            guard()
        case.update(current="reference", started=time.time())
        write(path / "case.json", case)
        t = now(cuda)
        ref = evaluate_targets(model, group, results)
        release(cuda)
        case.update(reference_seconds=now(cuda) - t)
        save_arrays(path / "reference.npz", **ref)
        guard()
        case.update(state="collected", external_seconds=time.perf_counter() - start)
        write(path / "case.json", case)
        write(
            path / "seal.json",
            {f.name: digest(f) for f in path.iterdir() if f.is_file()},
        )
        report = audit_case(path, tag, group, names, checks=not testing)
        write(path / "review.json", report)
        return report
    except BaseException as exc:
        write(
            path / "failure.json",
            {
                "error": type(exc).__name__,
                "detail": str(exc)[:500],
                "external_seconds": time.perf_counter() - start,
                "current": case.get("current"),
            },
        )
        raise
