"""One complete measurement at a time. Controllers never replace a completed call."""

import time
from contextlib import ExitStack

import numpy as np
import torch

from audit import load
from design import check, rank, read, save, seed, sha
from engines import ids, layout, projection
from plan import bank_for, estimate, interventions, profile, route, top
from verify import inspect
from work import Arm, cpu, native, now, propose, ranking, release, score, target


def propose_once(model, case, box, guard):
    cuda = model.device.type == "cuda"
    release(cuda)
    guard()
    g = case["group"]
    start = now(cuda)
    r = ranking(model, g["discovery"])
    masks = propose(len(r), case["n"], 0.20, seed("reports", g["id"]), r)
    release(cuda)
    elapsed = now(cuda) - start
    np.savez_compressed(box / "bank.npz", masks=masks, ranking=r)
    save(
        box / "proposal.json",
        {"group": g, "seconds": elapsed, "bank": sha(box / "bank.npz")},
    )
    seal(box)
    return masks


def seal(box):
    save(box / "seal.json", {p.name: sha(p) for p in box.iterdir() if p.is_file()})


@torch.no_grad()
def direct(model, row, tests):
    """Independent eager forwards. Capture donor operands without using the compiler cache."""
    body = layout(model)[0]
    heads = model.config.num_attention_heads
    vectors = {}
    with ExitStack() as hooks:
        for i, block in enumerate(body.layers):

            def pre(m, args, i=i):
                vectors[i, "a"] = args[0].detach().clone()

            def post(m, args, out, i=i):
                vectors[i, "m"] = out.detach().clone()

            hooks.enter_context(projection(block).register_forward_pre_hook(pre))
            hooks.enter_context(block.mlp.register_forward_hook(post))
        model(ids(model, row["d"]), use_cache=False)
    out = []
    x = ids(model, row["x"])
    for mask in tests.reshape(len(tests), len(body.layers), heads + 1):
        with ExitStack() as hooks:
            for i, block in enumerate(body.layers):

                def heads_hook(m, args, i=i, mask=mask):
                    value = args[0].clone().unflatten(-1, (heads, -1))
                    donor = vectors[i, "a"].unflatten(-1, (heads, -1))
                    idx = np.flatnonzero(~mask[i, :-1]).tolist()
                    if idx:
                        value[..., idx, :] = donor[..., idx, :]
                    return (value.flatten(-2),)

                def mlp_hook(m, args, out, i=i, mask=mask):
                    return vectors[i, "m"] if not mask[i, -1] else out

                hooks.enter_context(
                    projection(block).register_forward_pre_hook(heads_hook)
                )
                hooks.enter_context(block.mlp.register_forward_hook(mlp_hook))
            out.append(cpu(model(x, use_cache=False).logits[0, -1]))
    return np.stack(out)


def heldout(model, g, masks, order, dims, independent):
    tests = interventions(masks, order, dims, g["id"])
    logits = []
    tokens = []
    for row in g["test"]:
        y = (
            direct(model, row, tests)
            if independent
            else native(model, row, tests, full=True)
        )
        logits.append(y[:, [row["a"], row["b"]]])
        tokens.append(y.argmax(1))
    z = np.stack(logits)
    return {
        "sites": tests,
        "answers": z,
        "tokens": np.stack(tokens),
        "net": estimate(z),
    }


def full_reference(model, rows, bank, arms):
    graph = model.device.type == "cuda"
    truth = np.stack([native(model, r, bank, graph=graph) for r in rows])
    y = np.array([target(model, r) for r in rows])
    gold = rank(truth, y)
    ref = {"truth": truth, "targets": y, "masks": bank}
    for win in sorted({int(a["winner"]) for a in arms}):
        ref["v" + str(win)] = np.stack(
            [native(model, r, bank[[win]], full=True)[0] for r in rows]
        )
    return ref, gold


@torch.no_grad()
def execute(
    model, case, box, dims, guard, frozen=None, policy=None, source=None, fixture=False
):
    cuda = model.device.type == "cuda"
    check(cuda or fixture, "no CPU experiment")
    is_report = "group" in case
    if is_report:
        g = case["group"]
        rows = g["discovery"]
        old = read(source / "proposal.json")
        check(
            old["group"] == g and sha(source / "bank.npz") == old["bank"],
            "proposal drift",
        )
        a = load(source / "bank.npz")
        bank = a["masks"]
        proposal = old["seconds"]
    else:
        rows = [case["row"]]
        proposal = 0.0
        bank = bank_for(case, dims)
    start = time.time()
    save(box / "case.json", {"spec": case, "proposal": proposal, "started": start})
    outputs = []
    for i, method in enumerate(case["order"]):
        guard()
        release(cuda)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        begin = now(cuda)
        cap = 20 * 2**30
        if method in ("batch-policy", "learned") and cuda:
            free, total = torch.cuda.mem_get_info()
            cap = min(total, free + torch.cuda.memory_reserved()) - 2 * 2**30
        name = route(method, case, frozen, policy, cap)
        kind, b, graph = profile(name)
        width = (
            int(name[3:5])
            if name.startswith("fix")
            else (16 if name == "adaptive" else 0)
        )
        delta = (
            frozen["delta"]
            if name == "adaptive" and frozen
            else (0.0 if name == "adaptive" else None)
        )
        arm = Arm(kind, b, cuda and graph)
        obj, clock = score(
            model,
            None,
            arm,
            rows,
            bank,
            None,
            begin,
            [],
            "winner",
            width,
            delta,
            False if name == "fix32e" else None,
        )
        order = top(obj)
        end_search = now(cuda)
        if is_report:
            obj.update(heldout(model, g, bank, order, dims, False))
            check_start = now(cuda)
            verify = heldout(model, g, bank, order, dims, True)
            obj.update({f"check_{k}": v for k, v in verify.items()})
        end_effect = now(cuda)
        check_time = end_effect - check_start if is_report else 0.0
        release(cuda)
        end = now(cuda)
        stats = {
            "method": method,
            "selected": name,
            "capacity": cap,
            "search": end_search - begin,
            "intervention": end_effect - end_search - check_time,
            "verification": check_time,
            "cleanup": end - end_effect,
            "total": end - begin,
            "clock": clock,
        }
        if cuda:
            stats.update(
                base=base,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                remaining=torch.cuda.memory_allocated() - base,
            )
        np.savez_compressed(box / f"{i}.npz", **obj)
        save(box / f"{i}.json", stats)
        outputs.append(obj)
    guard()
    release(cuda)
    start_ref = now(cuda)
    ref, gold = full_reference(model, rows, bank, outputs)
    if is_report:
        ref.update(heldout(model, g, bank, gold, dims, True))
    release(cuda)
    audit_time = now(cuda) - start_ref
    np.savez_compressed(box / "reference.npz", **ref)
    save(box / "time.json", {"reference": audit_time, "wall": time.time() - start})
    seal(box)
    result = inspect(case, box, dims, frozen, policy, source, fixture)
    save(box / "review.json", result)
    return result
