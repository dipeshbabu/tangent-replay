"""Score one mask bank on many prompts, then compare ways to split the budget.

Replay and NNsight return the same scores, so one bank of scores shows which
circuit each method would pick under any split. Measured setup and scoring times
decide how many masks each method could afford before the deadline.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.phi2_allocation_pilot_protocol import (
    ARMS, CAPS, CHUNK, DENSITY, DISCOVERY, GRID, HELDOUT, RANKINGS, TEMPLATES, affordable, choose,
    masks_needed,
)
from experiments.phi2_budget_study import NNsightReplay, literal_for, targets_for
from experiments.phi_compiler_study import (
    CudaOps, ParallelPhi, contrast, equality, finish_request, make_context, numpy, save_json,
)
from experiments.pythia_compiler_study.inputs import digest, make_bank, seed_for
from experiments.pythia_compiler_study.ranking import rank_nodes
from tangent_replay.pythia_packed_compiler_v1 import evaluate_packed


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def replay_scorer(ctx):
    engine = CudaOps(ctx)

    def score(masks):
        result = evaluate_packed(ctx, masks, batch=CHUNK, operator_engine=engine)
        return np.asarray(result["contrasts"], dtype=np.float32)
    return score, lambda: engine.__exit__(None, None, None)


def nnsight_scorer(tracer):
    def build(ctx):
        control = NNsightReplay(tracer, ctx, np.ones((1, len(ctx.donor_mlp) * (
            ctx.model.config.num_attention_heads + 1)), dtype=bool))
        return control.evaluate, control.close
    return build


def score_prompt(model, record, banks, build):
    """Score every bank on one prompt. Return scores, target, setup and per-mask seconds."""
    start = clock()
    ctx = make_context(model, record)
    target = targets_for(ctx)
    score, close = build(ctx)
    ready = clock()
    values, chunks = [], []
    for masks in banks:
        rows = []
        for position in range(0, len(masks), CHUNK):
            began = clock()
            chunk = masks[position:position + CHUNK]
            rows.append(score(chunk))
            chunks.append((clock() - began) / len(chunk))
        values.append(np.concatenate(rows))
    close()
    # The first chunk captures graphs, so charge its excess to setup.
    mask_seconds = float(np.mean(chunks[1:] or chunks))
    first = min(CHUNK, len(banks[0]))
    setup = ready - start + max(0.0, chunks[0] - mask_seconds) * first
    return values, target, setup, mask_seconds


def heldout_outcomes(model, records, masks):
    """Compare each mask with the full model on every held-out prompt."""
    shape = (len(masks), len(records))
    agree, correct = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    log_prob, full_correct = np.zeros(shape), np.zeros(len(records), dtype=bool)
    for column, record in enumerate(records):
        ctx = make_context(model, record)
        label = int(ctx.clean_logits[0].argmax())
        logits = literal_for(ctx, masks)
        top = numpy(logits.argmax(dim=-1))
        agree[:, column], correct[:, column] = top == label, top == ctx.labels[0]
        log_prob[:, column] = numpy(logits.double().log_softmax(dim=-1)[:, label])
        full_correct[column] = label == ctx.labels[0]
    return {"agree": agree, "correct": correct, "log_prob": log_prob, "full_correct": full_correct}


def run_group(model, group, replay, nnsight):
    """Return a JSON summary and the arrays needed to recompute it."""
    ranks, rank_seconds = {}, {}
    for prompts in RANKINGS:
        start = clock()
        ranks[prompts] = rank_nodes(model, group["discovery"][:prompts])
        rank_seconds[prompts] = clock() - start
    seed = seed_for("phi2-allocation-bank-v1", group["group"])
    banks = [make_bank(len(ranks[r]), DENSITY, max(CAPS.values()), seed, ranks[r]) for r in RANKINGS]

    values = np.full((len(RANKINGS), DISCOVERY, max(CAPS.values())), np.nan, dtype=np.float32)
    targets, setups, speeds = np.zeros(DISCOVERY), [], []
    for i, record in enumerate(group["discovery"]):
        count = masks_needed(i)
        scored, targets[i], setup, speed = score_prompt(model, record, [bank[:count] for bank in banks], replay)
        for b, row in enumerate(scored):
            values[b, i, :count] = row
        setups.append(setup)
        speeds.append(speed)
    # Two chunks give NNsight one timed chunk that is free of graph capture.
    control, _, control_setup, control_speed = score_prompt(
        model, group["discovery"][0], [banks[0][:2 * CHUNK]], nnsight)
    backend = equality(torch.from_numpy(values[0, 0, :2 * CHUNK]), torch.from_numpy(control[0]))
    timing = {"replay": {"setup": float(np.mean(setups)), "mask": float(np.mean(speeds))},
              "nnsight": {"setup": control_setup, "mask": control_speed}}

    picks = []
    for b, ranking in enumerate(RANKINGS):
        for prompts, cap in CAPS.items():
            for count in GRID:
                if count <= cap:
                    picks.append({"kind": "grid", "ranking": ranking, "prompts": prompts, "masks": count,
                                  "index": choose(values[b], targets, prompts, count)})
            for arm in ARMS:
                count, capped = affordable(prompts, rank_seconds[ranking], timing[arm]["setup"], timing[arm]["mask"])
                picks.append({"kind": arm, "ranking": ranking, "prompts": prompts, "masks": count, "capped": capped,
                              "index": choose(values[b], targets, prompts, count) if count else None})
    kept = [p for p in picks if p["index"] is not None]
    chosen = np.stack([banks[RANKINGS.index(p["ranking"])][p["index"]] for p in kept])
    unique, inverse = np.unique(chosen, axis=0, return_inverse=True)
    for pick, row in zip(kept, inverse.reshape(-1)):
        pick["circuit"] = int(row)

    # Check every score behind a selected circuit against the unmodified model code.
    error = 0.0
    for i, record in enumerate(group["discovery"]):
        ctx = make_context(model, record)
        native = numpy(contrast(literal_for(ctx, unique), ctx.labels)).astype(np.float64)
        for pick in kept:
            score = values[RANKINGS.index(pick["ranking"]), i, pick["index"]]
            if np.isfinite(score):
                error = max(error, abs(float(score) - native[pick["circuit"]]))
    outcomes = heldout_outcomes(model, group["heldout"], unique)
    summary = {"group": group["group"], "template": group["template"], "rank_seconds": rank_seconds,
               "timing": timing, "picks": picks, "native_error": error, "backend_check": backend,
               "qualified": bool(error <= 1e-4 and backend["qualified"])}
    return summary, {"values": values, "targets": targets, "banks": np.stack(banks), "circuits": unique, **outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Finished groups here are kept, so a run can resume.")
    parser.add_argument("--groups", type=int, default=TEMPLATES, help="Run only the first N groups.")
    args = parser.parse_args()
    from nnsight import NNsight
    from transformers import AutoModelForCausalLM

    spec = json.loads(args.inputs.read_bytes())
    if (torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090"
            or digest(args.model / "tokenizer.json") != spec["tokenizer_sha256"]):
        raise ValueError("The GPU or tokenizer differs from the assignment.")
    if any((len(g["discovery"]), len(g["heldout"])) != (DISCOVERY, HELDOUT) for g in spec["groups"]):
        raise ValueError("The assignment has the wrong number of prompts.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    choices = {"inputs_sha256": digest(args.inputs), "driver_sha256": digest(__file__), "caps": {
        str(k): v for k, v in CAPS.items()}, "density": DENSITY, "torch": torch.__version__}
    saved = args.output / "choices.json"
    if saved.exists() and json.loads(saved.read_bytes()) != choices:
        raise ValueError("The output directory belongs to a different run.")
    save_json(saved, choices)
    native = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True,
        torch_dtype=torch.float32, attn_implementation="eager", device_map={"": 0},
    ).eval()
    model, tracer = ParallelPhi(native), NNsight(native.model)
    with torch.no_grad():
        for group in spec["groups"][:args.groups]:
            stem = args.output / f"group-{group['group']:02d}"
            if stem.with_suffix(".json").exists():
                continue
            allocated = torch.cuda.memory_allocated()
            start = clock()
            summary, arrays = run_group(model, group, replay_scorer, nnsight_scorer(tracer))
            summary["seconds"], summary["memory_delta"] = finish_request(start, allocated)
            np.savez_compressed(stem.with_suffix(".npz"), **arrays)
            save_json(stem.with_suffix(".json"), summary)
            print(json.dumps({k: summary[k] for k in ("group", "seconds", "qualified", "native_error", "timing")}),
                  flush=True)


if __name__ == "__main__":
    main()
