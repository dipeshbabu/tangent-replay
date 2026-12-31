"""Direct paired searches. Token assignments are fixed before access to pretrained weights."""

import time

import numpy as np
import torch

from audit import run_audit
from causal import measure, ranking_from
from design import N, check, methods, profile, save, seed, sha
from work import (
    Arm,
    clean,
    cpu,
    layout,
    native,
    now,
    propose,
    ranking,
    release,
    score,
    target,
)


@torch.no_grad()
def timed(model, method, selection, rows, masks, router=None):
    cuda = model.device.type == "cuda"
    release(cuda)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        resident = torch.cuda.memory_allocated()
    begin = now(cuda)
    selected = router() if router else method
    kind, batch, graph = profile(selected, selection)
    arm = Arm(kind, batch, cuda and graph)
    verify = 16 if selected in ("verify16", "adaptive") else 0
    delta = selection["delta"] if selected == "adaptive" else None
    a, c = score(
        model, None, arm, rows, masks, None, begin, [], "winner", verify, delta
    )
    stop = now(cuda)
    release(cuda)
    end = now(cuda)
    c.update(
        seconds=end - begin,
        cleanup=end - stop,
        arm={"method": kind, "batch": batch, "graph": cuda and graph},
        deadline=None,
        resource_limit=16 * 2**20,
    )
    if cuda:
        c.update(
            resident=resident,
            peak_reserved=torch.cuda.max_memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            restoration=torch.cuda.memory_allocated() - resident,
        )
    return selected, a, c


@torch.no_grad()
def anchors(model, row):
    size = len(layout(model)[0].layers) * (model.config.num_attention_heads + 1)
    m = np.array(
        [
            np.ones(size, bool),
            np.zeros(size, bool),
            np.arange(size) % 2 == 0,
            np.arange(size) % (model.config.num_attention_heads + 1)
            == model.config.num_attention_heads,
        ]
    )
    x = native(model, row, m, full=True)
    np.testing.assert_allclose(x[0], cpu(clean(model, row)), rtol=0, atol=1e-4)
    c = native(model, row, m, graph=True, full=True)
    np.testing.assert_allclose(x, c, rtol=0, atol=1e-4)
    check(np.array_equal(x.argmax(1), c.argmax(1)), "graph anchor")
    _sel, r, clock = timed(model, "replay32", None, [row], m)
    np.testing.assert_allclose(
        (x[:, row["a"]] - x[:, row["b"]]), r["values"][0], rtol=0, atol=1e-4
    )
    return {"native_max": float(abs(x - c).max()), "clock": clock["seconds"]}


@torch.no_grad()
def experiment(model, tag, dtype, g, selection, folder, guard):
    path = folder / g["id"]
    path.mkdir()
    gpu = model.device.type == "cuda"
    start = now(gpu)
    order = methods(g)
    case = {"state": "collecting", "group": g, "order": order, "started": time.time()}
    save(path / "case.json", case)
    rows = g["discovery"]
    if dtype == "float32":
        z = now(gpu)
        scores = ranking(model, rows)
        masks = propose(
            len(scores), 128 if g["dev"] else N, 0.2, seed("paired", g["id"]), scores
        )
        release(gpu)
        case["proposal_seconds"] = case["charged_proposal"] = now(gpu) - z
        np.savez_compressed(path / "bank.npz", ranking=scores, masks=masks)
    else:
        previous = folder.parent / (tag + "-float32") / g["id"]
        import json

        old = json.loads((previous / "case.json").read_bytes())
        check(
            old["state"] == "collected"
            and old["group"] == g
            and sha(previous / "bank.npz") == old["bank_sha"],
            "bank source drift",
        )
        with np.load(previous / "bank.npz", allow_pickle=False) as b:
            scores = b["ranking"]
            masks = b["masks"]
        case["proposal_seconds"] = old["proposal_seconds"]
        case["charged_proposal"] = 0.0
        np.savez_compressed(path / "bank.npz", ranking=scores, masks=masks)
    case["bank_sha"] = sha(path / "bank.npz")
    results = {}
    for i, name in enumerate(order):
        guard()
        case["active"] = name
        save(path / "case.json", case)
        t = now(gpu)
        _, a, c = timed(model, name, selection, rows, masks)
        elapsed = now(gpu) - t
        np.savez_compressed(path / f"arm-{i}.npz", **a)
        save(path / f"arm-{i}.json", {"name": name, "clock": c, "outer": elapsed})
        results[name] = a
    guard()
    case["active"] = "canonical"
    save(path / "case.json", case)
    t = now(gpu)
    truth = np.stack([native(model, r, masks, graph=gpu) for r in rows])
    targets = np.array([target(model, r) for r in rows])
    reference = {"truth": truth, "targets": targets, "masks": masks, "ranking": scores}
    for win in sorted({int(r["winner"]) for r in results.values()}):
        reference[f"v{win}"] = np.concatenate(
            [native(model, r, masks[[win]], full=True) for r in rows]
        )
    release(gpu)
    case["reference_seconds"] = now(gpu) - t
    np.savez_compressed(path / "reference.npz", **reference)
    if not g["dev"]:
        case["active"] = "heldout"
        save(path / "case.json", case)
        orders = {k: ranking_from(v) for k, v in results.items()}
        orders["reference"] = np.argsort(
            ((truth.astype(float) - targets[:, None]) ** 2).mean(0), kind="stable"
        )
        data, mapping, elapsed = measure(model, g, masks, orders)
        np.savez_compressed(path / "heldout.npz", **data)
        save(path / "interventions.json", mapping)
        case["causal_seconds"] = elapsed
    else:
        case["causal_seconds"] = 0.0
    guard()
    case.update(state="collected", external=now(gpu) - start)
    save(path / "case.json", case)
    save(path / "seal.json", {p.name: sha(p) for p in path.iterdir() if p.is_file()})
    report = run_audit(path, tag, g, selection, cpu_only=not gpu)
    save(path / "review.json", report)
    return report
