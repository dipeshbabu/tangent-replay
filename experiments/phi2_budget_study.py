"""Fixed-budget Phi-2 comparison on fresh IOI prompts."""
import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from experiments.phi_compiler_study import (
    CudaOps, LiteralReference, ParallelPhi, RESTORATION_ALLOWANCE, audit_reference,
    branch_mask, contrast, equality, finish_request, make_context, nnsight_trace,
    numpy, run_profile, save_json, selection,
)
from experiments.pythia_compiler_study.inputs import make_bank, seed_for
from experiments.pythia_compiler_study.ranking import rank_nodes
from routing_aware_atos.pythia_packed_compiler_v1 import evaluate_packed


DEADLINE = 60.0
RESERVE = 8.0
CAP = 4096
CHUNK = 128
DENSITIES = (0.20, 0.35, 0.50)
FLOOR = 0.80
MARGIN = 0.10
PROFILES = (("nnsight_graph", 1), ("packed_graph", 128))


class NNsightReplay:
    """Capture the qualified one-row NNsight profile once per request and prompt."""

    def __init__(self, tracer, ctx, example):
        self.ctx = ctx
        self.slot = branch_mask(ctx, example).clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            nnsight_trace(tracer, ctx, self.slot, stream=stream)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = contrast(nnsight_trace(tracer, ctx, self.slot, stream=stream), ctx.labels)

    def evaluate(self, masks):
        values = []
        for mask in branch_mask(self.ctx, masks).split(1):
            self.slot.copy_(mask)
            self.graph.replay()
            values.append(self.output.clone())
        return numpy(torch.cat(values)).copy()

    def close(self):
        torch.cuda.synchronize()
        self.graph = self.slot = self.output = None


def group_seed(group, stage):
    return seed_for("phi2-fixed-budget-v1", stage, group["group"])


def targets_for(ctx):
    return float(contrast(ctx.clean_logits, ctx.labels)[0])


def literal_for(ctx, mask):
    reference = LiteralReference(ctx, use_graph=False)
    try:
        return reference.run(mask)
    finally:
        reference.close()


def native_values(model, group, masks):
    values, targets = [], []
    for record in group["discovery"]:
        ctx = make_context(model, record)
        values.append(numpy(contrast(audit_reference(ctx, masks), ctx.labels)).copy())
        targets.append(targets_for(ctx))
    return np.asarray(values), np.asarray(targets, dtype=np.float64)


def heldout_native(model, group, mask):
    full, selected = [], []
    for record in group["heldout"]:
        ctx = make_context(model, record)
        full.append(numpy(ctx.clean_logits)[0].copy())
        selected.append(numpy(literal_for(ctx, mask))[0].copy())
    return np.asarray(selected), np.asarray(full)


def development_density(model, groups, output):
    records = []
    for group in groups:
        ranks = rank_nodes(model, group["discovery"])
        for density in DENSITIES:
            masks = make_bank(len(ranks), density, 128, group_seed(group, "development"), ranks)
            values, targets = native_values(model, group, masks)
            chosen = selection(values, targets)
            selected, full = heldout_native(model, group, masks[chosen:chosen + 1])
            row = {"group": group["group"], "density": density, "selected": chosen,
                   "agreed": int((selected.argmax(axis=-1) == full.argmax(axis=-1)).sum()),
                   "heldout": len(full)}
            records.append(row)
            np.savez_compressed(output / f"dev-{group['group']}-{density:.2f}.npz",
                                full=full, selected=selected, discovery=values, targets=targets, masks=masks)
            save_json(output / "density_development.json", records)
    averages = {
        d: sum(row["agreed"] for row in records if row["density"] == d) /
        sum(row["heldout"] for row in records if row["density"] == d)
        for d in DENSITIES
    }
    passing = [d for d in DENSITIES if averages[d] >= FLOOR]
    density = min(passing) if passing else max(DENSITIES, key=lambda d: (averages[d], -d))
    return density, averages, bool(passing)


def budget_search(model, tracer, group, arm, density, seed, *, deadline=DEADLINE, cap=CAP):
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    start = time.perf_counter()
    ranks = rank_nodes(model, group["discovery"])
    masks = make_bank(len(ranks), density, cap, seed, ranks)
    chunks, timings = [], []
    estimate = 8.0
    with ExitStack() as stack:
        contexts = [make_context(model, record) for record in group["discovery"]]
        targets = np.asarray([targets_for(ctx) for ctx in contexts], dtype=np.float64)
        if arm == 0:
            controls = []
            for ctx in contexts:
                control = NNsightReplay(tracer, ctx, masks[:1])
                controls.append(control)
                stack.callback(control.close)

            def score(i, batch):
                return controls[i].evaluate(batch)
        else:
            engines = [stack.enter_context(CudaOps(ctx)) for ctx in contexts]

            def score(i, batch):
                result = evaluate_packed(contexts[i], batch, batch=128, operator_engine=engines[i])
                return numpy(torch.as_tensor(result["contrasts"])).copy()

        for pos in range(0, cap, CHUNK):
            elapsed = time.perf_counter() - start
            if elapsed + RESERVE + 1.35 * estimate > deadline:
                break
            began = time.perf_counter()
            chunk = masks[pos:pos + CHUNK]
            chunks.append(np.stack([score(i, chunk) for i in range(len(contexts))]))
            torch.cuda.synchronize()
            current = time.perf_counter() - began
            timings.append({"started": elapsed, "seconds": current, "prefix": pos + CHUNK})
            # A first chunk may capture lazy graphs. Retain it until a replay
            # measurement is available, then bound admission by observed replays.
            estimate = max(row["seconds"] for row in (timings[1:] or timings))
        del score
    if arm == 0:
        del controls, control
    else:
        del engines
    values = np.concatenate(chunks, axis=1) if chunks else np.empty((2, 0), dtype=np.float32)
    count = values.shape[1]
    winner = selection(values, targets) if count and np.isfinite(values).all() else None
    validation = []
    if winner is not None:
        for i, ctx in enumerate(contexts):
            actual = torch.as_tensor(values[i, winner:winner + 1])
            expected = contrast(literal_for(ctx, masks[winner:winner + 1]), ctx.labels)
            validation.append(equality(actual, expected))
        del ctx, actual, expected
    del contexts, stack
    seconds, delta = finish_request(start, allocated)
    result = {"arm": arm, "profile": PROFILES[arm], "candidate_count": int(count), "seconds": seconds,
              "memory_delta": delta, "selected": winner, "chunks": timings, "validation": validation}
    result["production_qualified"] = bool(winner is not None and len(validation) == 2
                                          and all(c["qualified"] for c in validation)
                                          and seconds <= deadline and delta <= RESTORATION_ALLOWANCE)
    return result, {"masks": masks[:count], "values": values, "targets": targets}


def confirm(model, tracer, groups, density, output):
    for group in groups:
        number = group["group"]
        seed = group_seed(group, "confirmation")
        outcomes, data = {}, {}
        for arm in ((0, 1) if number % 2 == 0 else (1, 0)):
            row, values = budget_search(model, tracer, group, arm, density, seed)
            row.update(group=number, template=group["template"])
            outcomes[arm], data[arm] = row, values
            stem = output / f"group-{number:02d}-arm-{arm}"
            np.savez_compressed(stem.with_suffix(".npz"), **values)
            save_json(stem.with_suffix(".json"), row)
            print(json.dumps(row), flush=True)

        # Both production clocks have stopped. Compare against one independent
        # reference over the union of their common ordered prefixes.
        maximum = max(data.values(), key=lambda d: len(d["masks"]))["masks"]
        shared = all(np.array_equal(d["masks"], maximum[:len(d["masks"])]) for d in data.values())
        start_audit = time.perf_counter()
        if len(maximum):
            canonical, targets = native_values(model, group, maximum)
        else:
            canonical, targets = np.empty((2, 0)), np.array([0., 0.])
        saved = {"canonical": canonical, "targets": targets, "masks": maximum}
        audited = {"group": number, "same_proposal_prefix": shared, "arms": {}}
        for arm, row in outcomes.items():
            count = row["candidate_count"]
            opt = row["selected"]
            actual = data[arm]
            qualified = False
            if count and opt is not None:
                c = equality(torch.from_numpy(actual["values"]), torch.from_numpy(canonical[:, :count]))
                canonical_selection = selection(canonical[:, :count], targets)
                selected, full = heldout_native(model, group, actual["masks"][opt:opt + 1])
                evaluated = []
                for record in group["heldout"]:
                    ctx = make_context(model, record)
                    value = run_profile(tracer, ctx, actual["masks"][opt:opt + 1], PROFILES[arm], logits=True)
                    evaluated.append(numpy(value)[0].copy())
                del ctx, value
                evaluated = np.asarray(evaluated)
                held = equality(torch.from_numpy(evaluated), torch.from_numpy(selected), full=True)
                saved.update({f"heldout_method_{arm}": evaluated, f"heldout_reference_{arm}": selected,
                              f"heldout_full_{arm}": full})
                qualified = (row["production_qualified"] and shared and c["qualified"] and held["qualified"]
                             and opt == canonical_selection and np.array_equal(targets, actual["targets"]))
                audited["arms"][str(arm)] = {"discovery": c, "heldout": held, "canonical_selection": canonical_selection}
            audited["arms"].setdefault(str(arm), {})["qualified"] = bool(qualified)
        torch.cuda.synchronize()
        audited["audit_seconds"] = time.perf_counter() - start_audit
        np.savez_compressed(output / f"group-{number:02d}-reference.npz", **saved)
        save_json(output / f"group-{number:02d}-audit.json", audited)
        print(json.dumps(audited), flush=True)
    save_json(output / "terminal.json", {"state": "complete", "groups": len(groups)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from nnsight import NNsight
    from transformers import AutoModelForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if "RTX 3090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The registered comparison requires an RTX 3090.")
    if hashlib.sha256((args.model / "tokenizer.json").read_bytes()).hexdigest() != json.loads(
            args.inputs.read_text())["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the frozen assignment.")
    groups = json.loads(args.inputs.read_text())["groups"]
    assert len(groups["development"]) == 4 and len(groups["confirmation"]) == 18
    args.output.mkdir(exist_ok=False)
    started = time.perf_counter()
    native = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True,
        torch_dtype=torch.float32, attn_implementation="eager", device_map={"": 0},
    ).eval()
    save_json(args.output / "load.json", {"seconds": time.perf_counter() - started})
    model, tracer = ParallelPhi(native), NNsight(native.model)
    with torch.no_grad():
        density, averages, passed = development_density(model, groups["development"], args.output)
        save_json(args.output / "choices.json", {"density": density, "development_fidelity": averages,
                                                 "development_floor_met": passed, "profiles": PROFILES,
                                                 "inputs_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest()})
        print(f"Frozen density {density:g}; development fidelity {averages}.", flush=True)
        pilot = groups["development"][0]
        for arm in (0, 1):
            summary, saved = budget_search(model, tracer, pilot, arm, density, group_seed(pilot, "pilot"))
            save_json(args.output / f"pilot-{arm}.json", summary)
            np.savez_compressed(args.output / f"pilot-{arm}.npz", **saved)
            print(json.dumps(summary), flush=True)
            if not summary["production_qualified"]:
                save_json(args.output / "terminal.json", {"state": "development_gate_failed", "arm": arm})
                return
        confirm(model, tracer, groups["confirmation"], density, args.output)


if __name__ == "__main__":
    main()
