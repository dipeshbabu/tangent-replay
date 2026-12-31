"""Paired, fully charged searches and independent complete reference replay."""

import gc
import hashlib
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from engines import Engine, Schedule, ids, layout, prep, projection


def seed(*items):
    return int(hashlib.sha256(json.dumps(items).encode()).hexdigest()[:8], 16)


def propose(nodes, count, density, base, ranking=None):
    keep = max(1, round(nodes * density))
    if math.comb(nodes, keep) < count:
        raise ValueError("Bank too large at this density")
    rng = np.random.default_rng(base)
    if ranking is not None:
        if len(ranking) != nodes or not np.isfinite(ranking).all():
            raise ValueError("Invalid ranking")
        order = np.argsort(-np.abs(ranking), kind="stable")
    seen = set()
    result = []
    for trial in range(100000):
        if ranking is None or trial % 4 == 0 and trial > 0:
            ix = rng.choice(nodes, keep, replace=False)
        else:
            ix = order[:keep].copy()
            if trial:
                m = min(nodes - keep, math.ceil(keep * 0.25))
                ix[rng.choice(keep, m, replace=False)] = rng.choice(
                    order[keep:], m, replace=False
                )
        mask = np.zeros(nodes, bool)
        mask[ix] = True
        key = np.packbits(mask).tobytes()
        if key in seen:
            continue
        seen.add(key)
        result.append(mask)
        if len(result) == count:
            return np.array(result)
    raise ValueError("Distinct bank exhausted")


def ranking(model, rows, steps=5):
    """Original five-point node proposal, generalized to unequal attention width."""
    body = layout(model)[0]
    heads = model.config.num_attention_heads
    total = torch.zeros(
        (len(body.layers), heads + 1), dtype=torch.float64, device=model.device
    )
    captured = {}

    def head(k):
        def save(module, args):
            captured[k, 0] = args[0]

        return save

    def branch(k):
        def save(module, args, out):
            captured[k, 1] = out

        return save

    with ExitStack() as stack:
        for k, block in enumerate(body.layers):
            stack.enter_context(projection(block).register_forward_pre_hook(head(k)))
            stack.enter_context(block.mlp.register_forward_hook(branch(k)))
        for row in rows:
            with torch.no_grad():
                x, d = ids(model, row["x"]), ids(model, row["d"])
                model(x, use_cache=False)
                clean = {key: value.detach().clone() for key, value in captured.items()}
                model(d, use_cache=False)
                delta = {
                    key: captured[key].detach() - val for key, val in clean.items()
                }
                start = model.get_input_embeddings()(d)
                diff = model.get_input_embeddings()(x) - start
            for step in range(1, steps + 1):
                with torch.enable_grad():
                    z = (start + diff * (step / steps)).detach().requires_grad_()
                    logits = model(inputs_embeds=z, use_cache=False).logits[0, -1]
                    grad = torch.autograd.grad(
                        logits[row["a"]] - logits[row["b"]], tuple(captured.values())
                    )
                for key, g in zip(captured, grad, strict=True):
                    v = g.float() * delta[key].float()
                    if key[1]:
                        total[key[0], -1] += v.sum()
                    else:
                        total[key[0], :-1] += v.unflatten(-1, (heads, -1)).sum(
                            dim=(0, 1, 3)
                        )
                del logits, grad
    return (total / (len(rows) * steps)).flatten().cpu().numpy()


@dataclass(frozen=True)
class Arm:
    method: str
    batch: int
    graph: bool
    options: Schedule = field(default_factory=Schedule)

    def start(self, context, tracer=None):
        return Engine(
            context, self.method, self.batch, self.graph, self.options, tracer
        )


def now(cuda):
    if cuda:
        torch.cuda.synchronize()
    return time.perf_counter()


def release(cuda):
    gc.collect()
    if cuda:
        torch.cuda.synchronize()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def cpu(t):
    return t.detach().float().cpu().numpy()


def native(model, row, bank, graph=False, full=False):
    engine = Arm("native", 1, graph).start(prep(model, row))
    try:
        return cpu(engine.run(bank, full=full))
    finally:
        engine.close()


def clean(model, row):
    return model(ids(model, row["x"]), use_cache=False).logits[0, -1].float()


def target(model, row):
    z = clean(model, row)
    return float(z[row["a"]] - z[row["b"]])


def losses(values, targets):
    return ((values.astype(np.float64) - targets[:, None]) ** 2).mean(axis=0)


def select(model, rows, masks, loss, limit=16):
    short = np.argsort(loss, kind="stable")[:limit]
    agreement = []
    logp = []
    for row in rows:
        label = int(clean(model, row).argmax())
        y = native(model, row, masks[short], full=True)
        agreement.append(y.argmax(axis=1) == label)
        logp.append(torch.from_numpy(y).double().log_softmax(-1)[:, label].numpy())
    if not rows:
        return int(short[0]), {}
    a, b = np.array(agreement), np.array(logp)
    win = np.lexsort((short, loss[short], -b.mean(axis=0), -a.sum(axis=0)))[0]
    return int(short[win]), {"short": short, "votes": a, "confidence": b}


def score(
    model, tracer, arm, rows, masks, deadline, start, selection, mode, verify_k=0
):
    cuda = model.device.type == "cuda"
    engines = []
    counts = {}
    try:
        y = []
        for row in rows:
            c = prep(model, row)
            y.append(target(model, row))
            engines.append(arm.start(c, tracer))
        c = None
        y = np.asarray(y)
        donor_bytes = sum(
            v.numel() * v.element_size()
            for eng in engines
            for v in eng.c.cache.values()
            if isinstance(v, torch.Tensor)
        )
        ready = now(cuda)
        pre_graph = torch.cuda.memory_allocated() if cuda else 0
        finish = start + deadline if deadline else float("inf")
        stop = finish - (27 if selection else 8 + verify_k / 8)
        take = 0
        pieces = []
        chunks = []
        while take < len(masks):
            left = stop - now(cuda)
            if left <= 0 or (
                chunks
                and 1.35 * (chunks[-1] if len(chunks) == 1 else max(chunks[1:])) > left
            ):
                break
            width = min((128 if deadline else 256), len(masks) - take)
            t = now(cuda)
            group = masks[take : take + width]
            norms = [cpu(engine.run(group)) for engine in engines]
            pieces.append(np.stack(norms))
            take += width
            chunks.append(now(cuda) - t)
        if not pieces:
            raise RuntimeError("No complete chunks within time limit")
        if not all(np.isfinite(a).all() for a in pieces):
            raise ValueError("Nonfinite contrast")
        values = np.concatenate(pieces, axis=1)
        bank = masks[:take]
        loss = losses(values, y)
        # Keep raw batched scores untouched. Only the separate, ordered
        # shortlist is rescored. Local loss ties resolve in original bank order.
        correction_start = now(cuda)
        if verify_k:
            if selection or not 10 <= verify_k <= take:
                raise ValueError("Invalid shortlist")
            short = np.sort(np.argsort(loss, kind="stable")[:verify_k])
            corrected = []
            for eng in engines:
                eng.close()
                verifier = Arm("native", 1, False).start(eng.c)
                try:
                    corrected.append(cpu(verifier.run(bank[short])))
                finally:
                    verifier.close()
                    del verifier
            refined = np.stack(corrected)
            if not np.isfinite(refined).all():
                raise ValueError("Nonfinite correction")
            chosen = int(short[np.argmin(losses(refined, y))])
            extra = {"shortlist": short, "rescored": refined}
        else:
            chosen, extra = select(model, selection, bank, loss)
        correction_seconds = now(cuda) - correction_start
        checked = np.array([chosen])
        if mode == "sample":
            subset = np.random.default_rng(98113).choice(
                take, min(8, take), replace=False
            )
            checked = np.unique(np.append(subset, chosen))
        elif mode == "full":
            checked = np.arange(take)
        elif mode == "compatibility":
            checked = np.empty(0, int)
        elif mode != "winner":
            raise ValueError(mode)
        graph_storage = torch.cuda.memory_allocated() - pre_graph if cuda else 0
        validate_start = now(cuda)
        vectors = []
        checks = []
        for r, e in zip(rows, engines, strict=True):
            e.close()
            for k, v in e.counts.items():
                counts[k] = counts.get(k, 0) + int(v)
            if len(checked):
                ref = native(model, r, bank[checked], graph=cuda and mode == "full")
                checks.append(float(np.max(abs(ref - values[len(checks), checked]))))
            # No graph aliases from a previous native hook are retained.
            del e
        engines.clear()
        for r in rows:
            # The checked baseline returns its rescored single-mask result.
            final_arm = Arm("native", 1, False) if verify_k else arm
            ec = final_arm.start(prep(model, r), tracer)
            try:
                vectors.append(cpu(ec.run(bank[[chosen]], full=True))[0])
            finally:
                ec.close()
            del ec
        arrays = dict(
            values=values,
            targets=y,
            masks=bank,
            winner=np.asarray(chosen),
            chosen_vectors=np.stack(vectors),
            **extra,
        )
        return arrays, {
            "donor_activation_bytes": donor_bytes,
            "graph_phase_allocation_delta": graph_storage,
            "setup": ready - start,
            "verify_k": verify_k,
            "selection_seconds": correction_seconds,
            "chunks": chunks,
            "check_max": max(checks, default=None),
            "checked": len(checked),
            "validation": now(cuda) - validate_start,
            "counts": counts,
            "reached_cap": bool(deadline and take == len(masks)),
            "masks": take,
        }
    finally:
        for e in engines:
            e.close()


@torch.no_grad()
def request(
    model,
    tracer,
    arm,
    rows,
    count,
    density,
    key,
    selection=(),
    deadline=None,
    rank_count=0,
    mode="winner",
    structured=False,
    verify_k=0,
):
    cuda = model.device.type == "cuda"
    release(cuda)
    if cuda:
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    start = now(cuda)
    nodes = len(layout(model)[0].layers) * (model.config.num_attention_heads + 1)
    scores = ranking(model, rows[:rank_count]) if rank_count else None
    proposal = propose(nodes, count, density, key, scores)
    if structured:
        # Concentrate heads in a few layers without changing the node count.
        rng = np.random.default_rng(key)
        h = model.config.num_attention_heads
        layer_count = nodes // (h + 1)
        width = int(proposal[0].sum())
        proposal[:] = False
        for m in proposal:
            bands = rng.permutation(layer_count)
            order = (
                bands[:, None] * (h + 1)
                + np.array([rng.permutation(h + 1) for _ in bands])
            ).ravel()
            m[order[:width]] = True
        if len(np.unique(proposal, axis=0)) != count:
            raise ValueError("Duplicate structured mask")
    proposal_sec = now(cuda) - start
    result, meta = score(
        model, tracer, arm, rows, proposal, deadline, start, selection, mode, verify_k
    )
    if scores is not None:
        result["ranking"] = scores
    before_cleanup = now(cuda)
    release(cuda)
    end = now(cuda)
    meta.update(
        seconds=end - start,
        proposal=proposal_sec,
        cleanup=end - before_cleanup,
        validation_mode=mode,
        arm=asdict(arm),
        deadline=deadline,
        overrun=bool(deadline and end - start > deadline),
    )
    if cuda:
        meta.update(
            resident=base,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            restoration=torch.cuda.memory_allocated() - base,
        )
    return result, meta


@torch.no_grad()
def reference(model, rows, masks, winners, test, selection=(), prefixes=()):
    cuda = model.device.type == "cuda"
    begin = now(cuda)
    truth = {
        "masks": masks,
        "targets": np.array([target(model, r) for r in rows]),
        "canonical": np.stack([native(model, r, masks, graph=cuda) for r in rows]),
    }
    for j, w in enumerate(winners):
        if w is None:
            continue
        truth[f"vector{j}"] = np.concatenate(
            [native(model, r, masks[[w]], full=True) for r in rows]
        )
        if test:
            truth[f"test{j}"] = np.concatenate(
                [native(model, r, masks[[w]], full=True) for r in test]
            )
    if test:
        truth["full"] = np.stack([cpu(clean(model, r)) for r in test])
        truth["labels"] = np.array([r["a"] for r in test])
    if selection:
        for j, count in enumerate(prefixes):
            if count == 0:
                continue
            chosen, extra = select(
                model,
                selection,
                masks[:count],
                losses(truth["canonical"][:, :count], truth["targets"]),
            )
            truth[f"selected{j}"] = np.array(chosen)
            truth[f"votes{j}"] = extra["votes"]
            truth[f"confidence{j}"] = extra["confidence"]
    release(cuda)
    return truth, now(cuda) - begin
