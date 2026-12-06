"""Paired Phi-2 Pythia-protocol follow-up with an independent NNsight control."""
from __future__ import annotations

from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import gc
import json
import time

import numpy as np
import torch

from experiments.pythia_compiler_study.inputs import make_bank, seed_for
from experiments.pythia_compiler_study.ranking import rank_nodes
from routing_aware_atos import pythia_canonical_compiler_v1 as primitive
from routing_aware_atos.pythia_compiler_v1 import prepare
from routing_aware_atos.pythia_packed_compiler_v1 import evaluate_packed


TOLERANCE = 1e-4
RESTORATION_ALLOWANCE = 16 * 1024**2
PROFILES = {"nnsight_graph": (1,), "nnsight": (1, 8, 32, 64), "nnsight_skip": (1, 8, 32, 64),
            "packed": (32, 128), "packed_graph": (128,)}


class AttentionView:
    """Bind the compiler's operator interface to unmodified native Phi attention."""

    def __init__(self, attention):
        self.native = attention

    @property
    def dense(self):
        return self.native.dense

    @dense.setter
    def dense(self, projection):
        self.native.dense = projection

    def register_forward_hook(self, hook):
        return self.native.register_forward_hook(hook)

    def __call__(self, value, *, layer_past, **options):
        return self.native(value, past_key_value=layer_past, **options)


class ParallelPhi:
    def __init__(self, model):
        if model.config.model_type != "phi" or model.config._attn_implementation != "eager":
            raise ValueError("This adapter requires native eager Phi.")
        self.native = model
        self.config = SimpleNamespace(
            use_parallel_residual=True, _attn_implementation="eager",
            **{k: getattr(model.config, k) for k in
               ("hidden_size", "num_attention_heads", "num_hidden_layers", "vocab_size")},
        )
        core = model.model
        layers = [
            SimpleNamespace(attention=AttentionView(block.self_attn),
                            mlp=block.mlp, input_layernorm=block.input_layernorm,
                            post_attention_layernorm=block.input_layernorm)
            for block in core.layers
        ]
        self.gpt_neox = SimpleNamespace(
            layers=layers, embed_in=core.embed_tokens, emb_dropout=core.embed_dropout,
            final_layer_norm=core.final_layernorm, rotary_emb=core.rotary_emb,
            _update_causal_mask=core._update_causal_mask,
        )
        self.embed_out = model.lm_head

    def __getattr__(self, name):
        return getattr(self.native, name)

    def __call__(self, *args, **kwargs):
        return self.native(*args, **kwargs)


class CudaOps:
    """Capture Phi's original-shaped primitives lazily within one request."""

    def __init__(self, context):
        self.context = context
        self.graphs = {}
        self.stream = torch.cuda.Stream()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.graphs.clear()
        torch.cuda.empty_cache()

    def validate(self, context):
        if context is not self.context:
            raise ValueError("A graph was used with another intervention context.")

    def run(self, key, function, *values):
        if key not in self.graphs:
            slots = tuple(value.clone() for value in values)
            graph = torch.cuda.CUDAGraph()
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                function(*slots)
            self.stream.synchronize()
            with torch.cuda.stream(self.stream):
                graph.capture_begin()
                try:
                    output = function(*slots)
                finally:
                    graph.capture_end()
            self.graphs[key] = (slots, output, graph)
        slots, output, graph = self.graphs[key]
        for slot, value in zip(slots, values):
            slot.copy_(value)
        graph.replay()
        return output.clone()

    def preprojection(self, layer, residual):
        ctx = self.context
        block = ctx.model.gpt_neox.layers[layer]
        return self.run(("attention", layer), lambda x: primitive._preprojection(ctx, block, x), residual)

    def project(self, layer, vectors, mask):
        ctx = self.context
        block = ctx.model.gpt_neox.layers[layer]
        return self.run(("projection", layer),
                        lambda x, keep: primitive._project(ctx, block, x, keep, layer), vectors, mask)

    def mlp(self, layer, rows):
        block = self.context.model.gpt_neox.layers[layer]
        return self.run(("mlp", layer), lambda x: block.mlp(block.post_attention_layernorm(x)), rows)

    def normalize(self, residual):
        return self.run("norm", self.context.model.gpt_neox.final_layer_norm, residual)

    def readout(self, states):
        return self.run("readout", self.context.model.embed_out, states)


def branch_mask(ctx, masks):
    return torch.as_tensor(masks, device=ctx.input_ids.device).reshape(
        len(masks), len(ctx.donor_mlp), ctx.model.config.num_attention_heads + 1)


def patch_heads(native, keep, donor):
    heads = keep.shape[1]
    view = native.reshape(*native.shape[:2], heads, -1)
    return torch.where(keep[:, None, :, None], view, donor.reshape(1, *view.shape[1:])).reshape_as(native)


def patch_mlp(native, keep, donor):
    return torch.where(keep[:, None, None], native, donor)


class LiteralReference:
    """Original Phi forward with independent Torch hooks and a serial CUDA replay."""

    def __init__(self, context, use_graph):
        self.context = context
        self.model = context.model.native
        self.graph = None
        self.mask = branch_mask(context, np.ones((1, len(context.donor_mlp) *
                                                  (context.model.config.num_attention_heads + 1)), dtype=bool))
        hooks = []
        for k, block in enumerate(self.model.model.layers):
            def pre_hook(module, args, index=k):
                return (patch_heads(args[0], self.mask[:, index, :-1], context.donor_heads[index]),)

            def mlp_hook(module, args, output, index=k):
                return patch_mlp(output, self.mask[:, index, -1], context.donor_mlp[index])

            hooks.append(block.self_attn.dense.register_forward_pre_hook(pre_hook))
            hooks.append(block.mlp.register_forward_hook(mlp_hook))
        try:
            if use_graph:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self.forward()
                stream.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self.forward()
        except BaseException:
            for hook in hooks:
                hook.remove()
            raise
        self.hooks = hooks

    def forward(self):
        ctx = self.context
        return self.model(ctx.input_ids, use_cache=False).logits[:, -1]

    def run(self, masks):
        output = []
        for mask in branch_mask(self.context, masks).split(1):
            self.mask.copy_(mask)
            if self.graph is None:
                output.append(self.forward())
            else:
                self.graph.replay()
                output.append(self.output.clone())
        return torch.cat(output)

    def close(self):
        for hook in reversed(self.hooks):
            hook.remove()
        self.graph = None
        self.output = None


def nnsight_trace(tracer, ctx, bits, present=None, stream=None):
    ids = ctx.input_ids.expand(len(bits), -1).contiguous()
    with tracer.trace(ids, use_cache=False):
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            for index in range(len(ctx.donor_heads)):
                layer = tracer.layers[index]
                if present is not None and not present[index, :-1].any():
                    donor_attention = ctx.donor_attention[index].expand(len(bits), -1, -1)
                    layer.self_attn.skip((donor_attention, None, None))
                else:
                    project = layer.self_attn.dense
                    heads = project.input
                    heads[:] = patch_heads(heads, bits[:, index, :-1], ctx.donor_heads[index])
                if present is not None and not present[index, -1]:
                    layer.mlp.skip(ctx.donor_mlp[index].expand(len(bits), -1, -1))
                else:
                    mlp = layer.mlp.output
                    mlp[:] = patch_mlp(mlp, bits[:, index, -1], ctx.donor_mlp[index])
            final_states = tracer.output[0][:, -1].save()
    return ctx.model.embed_out(final_states)


def nnsight_logits(tracer, ctx, masks, batch, *, skip=False):
    outputs = []
    branch_count = ctx.model.config.num_attention_heads + 1
    bits_all = masks.reshape(len(masks), len(ctx.donor_heads), branch_count)
    for start, bits in enumerate(branch_mask(ctx, masks).split(batch)):
        present = bits_all[start * batch:(start + 1) * batch].any(axis=0) if skip else None
        outputs.append(nnsight_trace(tracer, ctx, bits, present))
    return torch.cat(outputs)


def nnsight_graph(tracer, ctx, masks, *, logits):
    bits = branch_mask(ctx, masks)
    slot = bits[:1].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        nnsight_trace(tracer, ctx, slot, stream=stream)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = nnsight_trace(tracer, ctx, slot, stream=stream)
        if not logits:
            output = contrast(output, ctx.labels)
    values = []
    for mask in bits.split(1):
        slot.copy_(mask)
        graph.replay()
        values.append(output.clone())
    torch.cuda.synchronize()
    return torch.cat(values)


def run_profile(tracer, ctx, masks, profile, *, logits=False):
    method, batch = profile
    if method == "nnsight_graph":
        return nnsight_graph(tracer, ctx, masks, logits=logits)
    if method.startswith("nnsight"):
        output = nnsight_logits(tracer, ctx, masks, batch, skip=method.endswith("_skip"))
        return output if logits else contrast(output, ctx.labels)
    manager = CudaOps(ctx) if method == "packed_graph" else nullcontext()
    with manager as ops:
        outcome = evaluate_packed(ctx, masks, batch=batch, return_logits=logits, operator_engine=ops)
    key = "logits" if logits else "contrasts"
    return torch.as_tensor(outcome[key])


def contrast(logits, labels):
    return logits[:, labels[0]] - logits[:, labels[1]]


def numpy(value):
    return value.detach().cpu().numpy()


def equality(actual, expected, *, full=False):
    # Subtract in FP64 so rounding in the audit cannot hide an FP32 discrepancy.
    a, b = numpy(actual), numpy(expected)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"qualified": False, "reason": "shape_or_nonfinite"}
    difference = a.astype(np.float64) - b
    absolute = float(np.abs(difference).max())
    result = {"qualified": absolute <= TOLERANCE, "absolute": absolute}
    if full:
        infinity = float((np.abs(difference).max(axis=-1) / np.maximum(1, np.abs(b).max(axis=-1))).max())
        l2 = float((np.linalg.norm(difference, axis=-1) / np.maximum(1, np.linalg.norm(b, axis=-1))).max())
        argmax = bool(np.array_equal(a.argmax(axis=-1), b.argmax(axis=-1)))
        result.update(qualified=result["qualified"] and max(infinity, l2) <= TOLERANCE and argmax,
                      scaled_infinity=infinity, scaled_l2=l2, argmax=argmax)
    return result


def audit_reference(ctx, masks):
    eager = LiteralReference(ctx, use_graph=False)
    try:
        anchors = eager.run(masks[: min(len(masks), 4)])
    finally:
        eager.close()
    if ctx.input_ids.device.type == "cpu":
        return anchors
    graph = LiteralReference(ctx, use_graph=True)
    try:
        gate = equality(graph.run(masks[: len(anchors)]), anchors, full=True)
        if not gate["qualified"]:
            raise ValueError(f"Independent graph versus eager qualification failed: {gate}")
        return graph.run(masks)
    finally:
        graph.close()


def anchor_masks(model):
    width = len(model.gpt_neox.layers) * (model.config.num_attention_heads + 1)
    masks = np.zeros((4, width), dtype=bool)
    masks[0] = True
    masks[2, :model.config.num_attention_heads:2] = True
    masks[3, -1] = True
    return masks


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def make_context(model, record):
    return prepare(model, record["input_ids"], record["donor_input_ids"], record["labels"])


def finish_request(started, allocated):
    torch.cuda.synchronize()
    gc.collect()
    # The follow-up uses an isolated process. CUDA graph streams have exited
    # before this boundary. Charge release of their cuBLAS workspaces to both arms.
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return elapsed, int(torch.cuda.memory_allocated() - allocated)


def timed_bank(model, tracer, record, masks, profile):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    ctx = make_context(model, record)
    result = numpy(run_profile(tracer, ctx, masks, profile)).copy()
    del ctx
    seconds, delta = finish_request(start, before)
    return result, seconds, delta


def selection(values, targets):
    return int(np.argmin(((values.astype(np.float64) - targets[:, None]) ** 2).mean(axis=0)))


def timed_search(model, tracer, group, profile, seed):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    scores = rank_nodes(model, group["discovery"])
    masks = make_bank(len(scores), .1, 1024, seed, scores)
    values, targets, audit, saved = [], [], [], {}
    for record in group["discovery"]:
        ctx = make_context(model, record)
        values.append(numpy(run_profile(tracer, ctx, masks, profile)).copy())
        targets.append(float(contrast(ctx.clean_logits, ctx.labels)[0]))
    del ctx
    values, targets = np.asarray(values), np.asarray(targets, dtype=np.float64)
    index = selection(values, targets)
    winner = masks[index:index + 1]
    for k, record in enumerate(group["discovery"] + group["heldout"]):
        ctx = make_context(model, record)
        ref = LiteralReference(ctx, use_graph=False)
        try:
            expected = ref.run(winner)
        finally:
            ref.close()
        if k < 2:
            actual = torch.tensor(values[k, index:index + 1])
            check = equality(actual, contrast(expected, ctx.labels))
        else:
            actual = run_profile(tracer, ctx, winner, profile, logits=True)
            check = equality(actual, expected, full=True)
            saved.update({
                f"heldout_{k}_actual": numpy(actual).copy(),
                f"heldout_{k}_reference": numpy(expected).copy(),
                f"heldout_{k}_full": numpy(ctx.clean_logits).copy(),
            })
        audit.append(check)
    del ctx, ref, expected, actual
    seconds, delta = finish_request(start, before)
    saved.update(masks=masks, scores=scores, discovery=values, targets=targets)
    return saved, {"seconds": seconds, "memory_delta": delta, "selected": index, "selected_checks": audit}


def development(model, tracer, groups, nodes, path):
    rows = []
    for task, stages in groups.items():
        for group in stages["development"]:
            record = group["discovery"][0]
            masks = make_bank(nodes, .1, 256, seed_for("phi-independent-dev", task, group["group"]))
            ctx = make_context(model, record)
            reference = audit_reference(ctx, masks)
            expected = contrast(reference, ctx.labels).cpu()
            anchors = anchor_masks(model)
            anchor_reference = audit_reference(ctx, anchors)
            for method, sizes in PROFILES.items():
                for size in sizes:
                    profile = (method, size)
                    row = {"task": task, "group": group["group"], "profile": list(profile)}
                    try:
                        result, elapsed, delta = timed_bank(model, tracer, record, masks, profile)
                        check = equality(torch.from_numpy(result), expected)
                        vectors = equality(run_profile(tracer, ctx, anchors, profile, logits=True),
                                           anchor_reference, full=True)
                        row.update(seconds=elapsed, memory_delta=delta, contrast=check, anchors=vectors,
                                   qualified=bool(check["qualified"] and vectors["qualified"] and
                                                  delta <= RESTORATION_ALLOWANCE))
                    except (RuntimeError, ValueError, TypeError, AttributeError) as error:
                        row.update(qualified=False, error=f"{type(error).__name__}: {error}")
                        gc.collect()
                        torch.cuda.empty_cache()
                    rows.append(row)
                    save_json(path, rows)
                    print(row, flush=True)
            del ctx, reference, expected, anchor_reference
    qualified = {}
    for method in PROFILES:
        for size in PROFILES[method]:
            key = (method, size)
            cells = [row for row in rows if tuple(row["profile"]) == key]
            if len(cells) == 4 and all(row["qualified"] for row in cells):
                qualified[key] = sum(cell["seconds"] for cell in cells) / 4
    controls = [profile for profile in qualified if profile[0].startswith("nnsight")]
    candidates = [profile for profile in qualified if profile[0].startswith("packed")]
    if not controls or not candidates:
        raise RuntimeError("No numerically qualified development profile in one arm.")
    return min(controls, key=qualified.__getitem__), min(candidates, key=qualified.__getitem__)


def benchmark(args, model, tracer):
    root = args.output
    assignment = json.loads(args.inputs.read_text())
    if assignment["model_outcomes_used"]:
        raise ValueError("Outcome-free input assignment required.")
    nodes = len(model.gpt_neox.layers) * (model.config.num_attention_heads + 1)
    if args.repair:
        return repaired_confirmation(args, model, tracer, assignment, nodes)
    with torch.no_grad():
        profiles = development(model, tracer, assignment["tasks"], nodes, root / "development.json")
        save_json(root / "choices.json", {
            "nnsight": profiles[0], "compiled": profiles[1],
            "inputs_sha256": sha256(args.inputs.read_bytes()).hexdigest(),
            "driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        })
        for task, stages in assignment["tasks"].items():
            for group in stages["confirmation"]:
                number = group["group"]
                seed = seed_for("phi-independent-confirmation", task, number)
                scores = rank_nodes(model, group["discovery"])
                registered_masks = make_bank(nodes, .1, 1024, seed, scores)
                canonical, clean_targets = [], []
                for record in group["discovery"]:
                    ctx = make_context(model, record)
                    canonical.append(numpy(contrast(audit_reference(ctx, registered_masks), ctx.labels)).copy())
                    clean_targets.append(float(contrast(ctx.clean_logits, ctx.labels)[0]))
                del ctx
                canonical = np.asarray(canonical)
                targets = np.asarray(clean_targets, dtype=np.float64)
                best = selection(canonical, targets)
                np.savez_compressed(root / f"{task}-{number}-reference.npz",
                                    masks=registered_masks, canonical=canonical, targets=targets)
                for repetition in range(2):
                    order = (0, 1) if (number + repetition) % 2 == 0 else (1, 0)
                    for arm in order:
                        outcome, row = timed_search(model, tracer, group, profiles[arm], seed)
                        bank, seconds, delta = timed_bank(
                            model, tracer, group["discovery"][0], registered_masks, profiles[arm]
                        )
                        bank_check = equality(torch.from_numpy(bank), torch.from_numpy(canonical[0]))
                        vector_check = equality(torch.from_numpy(outcome["discovery"]), torch.from_numpy(canonical))
                        same_bank = bool(np.array_equal(registered_masks, outcome["masks"]))
                        selected = row["selected"] == best
                        row.update(task=task, group=number, repetition=repetition, arm=arm, profile=profiles[arm],
                                   bank_seconds=seconds, bank_memory_delta=delta, bank_check=bank_check,
                                   discovery_check=vector_check, same_bank=same_bank, canonical_selection=best,
                                   selected_matches_reference=selected,
                                   qualified=bool(bank_check["qualified"] and vector_check["qualified"] and same_bank
                                                  and selected and all(c["qualified"] for c in row["selected_checks"])
                                                  and max(row["memory_delta"], delta) <= RESTORATION_ALLOWANCE))
                        stem = root / f"{task}-{number}-{repetition}-{arm}"
                        np.savez_compressed(stem.with_suffix(".npz"), primary_bank=bank, **outcome)
                        save_json(stem.with_suffix(".json"), row)
                        print(row, flush=True)
        save_json(root / "terminal.json", {"fixed_work_groups": 16, "state": "complete"})


def repaired_confirmation(args, model, tracer, assignment, nodes):
    """Confirm complete-search time on groups untouched by the interrupted run."""
    root = args.output
    prior = assignment["development_choices"]
    profiles = tuple(tuple(prior[role]) for role in ("nnsight", "compiled"))
    admitted = []
    with torch.no_grad():
        # Use exposed development prompts to check the repaired request boundary
        # at the full bank size before submitting the new confirmation groups.
        for task, stages in assignment["tasks"].items():
            group = stages["development"][0]
            for profile in profiles:
                _, checks = timed_search(model, tracer, group, profile, seed_for("phi-cleanup-dev", task))
                checks.update(task=task, profile=profile,
                              qualified=bool(checks["memory_delta"] <= RESTORATION_ALLOWANCE and
                                             all(c["qualified"] for c in checks["selected_checks"])))
                admitted.append(checks)
                save_json(root / "boundary_qualification.json", admitted)
                print(checks, flush=True)
        if not all(row["qualified"] for row in admitted):
            raise RuntimeError("The complete-request cleanup did not qualify.")
        save_json(root / "choices.json", {
            "nnsight": profiles[0], "compiled": profiles[1],
            "inputs_sha256": sha256(args.inputs.read_bytes()).hexdigest(),
            "driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        })
        for task in ("ioi", "colors"):
            for group in assignment["tasks"][task]["confirmation"]:
                number = group["group"]
                seed = seed_for("phi-independent-confirmation", task, number)
                scores = rank_nodes(model, group["discovery"])
                masks = make_bank(nodes, .1, 1024, seed, scores)
                canonical, targets = [], []
                for record in group["discovery"]:
                    ctx = make_context(model, record)
                    canonical.append(numpy(contrast(audit_reference(ctx, masks), ctx.labels)).copy())
                    targets.append(float(contrast(ctx.clean_logits, ctx.labels)[0]))
                del ctx
                canonical, targets = np.asarray(canonical), np.asarray(targets, dtype=np.float64)
                best = selection(canonical, targets)
                np.savez_compressed(root / f"{task}-{number}-reference.npz",
                                    masks=masks, canonical=canonical, targets=targets)
                order = (0, 1) if number % 2 == 0 else (1, 0)
                for arm in order:
                    outcome, row = timed_search(model, tracer, group, profiles[arm], seed)
                    check = equality(torch.from_numpy(outcome["discovery"]), torch.from_numpy(canonical))
                    same_bank = bool(np.array_equal(outcome["masks"], masks))
                    selected = row["selected"] == best
                    row.update(task=task, group=number, repetition=0, arm=arm, profile=profiles[arm],
                               bank_seconds=None, bank_memory_delta=None, discovery_check=check,
                               same_bank=same_bank, selected_matches_reference=selected,
                               canonical_selection=best,
                               qualified=bool(check["qualified"] and same_bank and selected
                                              and all(c["qualified"] for c in row["selected_checks"])
                                              and row["memory_delta"] <= RESTORATION_ALLOWANCE))
                    stem = root / f"{task}-{number}-0-{arm}"
                    np.savez_compressed(stem.with_suffix(".npz"), **outcome)
                    save_json(stem.with_suffix(".json"), row)
                    print(row, flush=True)
        save_json(root / "terminal.json", {"fixed_work_groups": 16, "state": "complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "gpu_smoke", "run"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    from nnsight import NNsight
    from transformers import AutoModelForCausalLM, PhiConfig, PhiForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if args.mode == "smoke":
        torch.manual_seed(1217)
        model = PhiForCausalLM(PhiConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                                         num_hidden_layers=4, num_attention_heads=4,
                                         _attn_implementation="eager")).eval()
        record = dict(input_ids=list(range(1, 9)), donor_input_ids=[1, 3, 2, 4, 5, 6, 9, 8], labels=[4, 15])
    else:
        props = torch.cuda.get_device_properties(0)
        if "RTX 3090" not in props.name:
            raise RuntimeError(f"Registered RTX 3090 required, found {props.name}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.float32, attn_implementation="eager",
            low_cpu_mem_usage=True, device_map={"": 0},
        ).eval()
        record = json.loads(args.inputs.read_text())["tasks"]["ioi"]["development"][0]["discovery"][0]
    view = ParallelPhi(model)
    args.output.mkdir(parents=True, exist_ok=True)
    # NNsight keeps the independent execution surface confined to the native model core.
    tracer = NNsight(model.model)
    with torch.no_grad():
        ctx = make_context(view, record)
        masks = anchor_masks(view)
        ref = audit_reference(ctx, masks)
        if not equality(ref[:1], ctx.clean_logits, full=True)["qualified"]:
            raise ValueError("The all-retained literal anchor differs from the clean forward.")
        gate = {}
        profiles = [("nnsight", 1), ("nnsight", 4), ("nnsight_skip", 1), ("packed", 4)]
        if args.mode == "gpu_smoke":
            profiles += [("nnsight_graph", 1), ("packed_graph", 4)]
        for profile in profiles:
            try:
                gate[str(profile)] = equality(run_profile(tracer, ctx, masks, profile, logits=True),
                                              ref, full=True)
            except Exception as error:
                gate[str(profile)] = {"qualified": False, "error": str(error)}
        save_json(args.output / "initial_smoke.json", gate)
        print(gate, flush=True)
    if not gate["('nnsight', 1)"]["qualified"] or not gate["('packed', 4)"]["qualified"]:
        raise ValueError("The same-intervention smoke gate failed.")
    if args.mode == "run":
        del ctx, ref
        benchmark(args, view, tracer)


if __name__ == "__main__":
    main()
