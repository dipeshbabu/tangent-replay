"""Score one mask bank on many prompts, then compare ways to split the budget.

Replay and NNsight return the same scores, so one bank of scores shows which
circuit each method would pick under any split. Measured times give an estimate of
how many masks each method could score before the deadline. A side test
checks how fast batched NNsight is and whether its rounding changes the choice.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments import phi2_allocation_pilot_protocol as protocol
from experiments.phi2_allocation_pilot_protocol import (
    ARMS, BATCH_MASKS, BATCH_PROMPTS, BATCHES, CAPS, CHUNK, DENSITY, DISCOVERY, GRID, GROUPS_PER_TEMPLATE, RANKINGS,
    SKIP_DENSITIES, TEMPLATES, TIMING_MASKS, affordable, attention_skipped, check_assignment, choose, compare_batched,
    masks_needed, search_seconds,
)
from experiments.phi2_budget_study import NNsightReplay, literal_for, targets_for
from experiments.phi_compiler_study import (
    CudaOps, ParallelPhi, RESTORATION_ALLOWANCE, branch_mask, contrast, equality, finish_request, make_context, numpy,
    save_json,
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


class BatchedNNsight(NNsightReplay):
    """Replay one graph over many masks, padding the last batch with its final mask."""

    def evaluate(self, masks):
        size = len(self.slot)
        padded = np.concatenate([masks, np.repeat(masks[-1:], -len(masks) % size, axis=0)])
        values = []
        for batch in branch_mask(self.ctx, padded).split(size):
            self.slot.copy_(batch)
            self.graph.replay()
            values.append(self.output.clone())
        return numpy(torch.cat(values))[:len(masks)].copy()


def nnsight_scorer(tracer, size=1):
    method = NNsightReplay if size == 1 else BatchedNNsight

    def build(ctx):
        control = method(tracer, ctx, np.ones((size, len(ctx.donor_mlp) * (
            ctx.model.config.num_attention_heads + 1)), dtype=bool))
        return control.evaluate, control.close
    return build


def score_prompt(model, record, banks, build):
    """Score every bank on one prompt. Return scores, target, preparation and chunk seconds by bank."""
    start = clock()
    ctx = make_context(model, record)
    target = targets_for(ctx)
    score, close = build(ctx)
    ready = clock()
    values, chunks = [], []
    for masks in banks:
        rows, seconds = [], []
        for position in range(0, len(masks), CHUNK):
            began = clock()
            chunk = masks[position:position + CHUNK]
            rows.append(score(chunk))
            seconds.append(clock() - began)
        values.append(np.concatenate(rows))
        chunks.append(seconds)
    close()
    return values, target, ready - start, chunks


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


def measure_batches(model, group, bank, exact, targets, batched, replay_chunks):
    """Time each batch size on masks and prompts Replay also scored. Return rows and scores."""
    rows, scores = {}, {}
    # Leave out the first chunk of each run, which captures graphs.
    replay = np.mean([chunks[0][1:BATCH_MASKS // CHUNK] for chunks in replay_chunks[:BATCH_PROMPTS]])
    for size, build in batched.items():
        runs = [score_prompt(model, record, [bank[:BATCH_MASKS]], build)
                for record in group["discovery"][:BATCH_PROMPTS]]
        scores[f"batched_{size}"] = np.stack([run[0][0] for run in runs])
        chunk = np.mean([run[3][0][1:] for run in runs])
        rows[size] = {"mask": float(chunk / CHUNK), "replay_mask": float(replay / CHUNK),
                      "preparation": float(np.mean([run[2] for run in runs])),
                      **compare_batched(scores[f"batched_{size}"], exact, targets)}
    return rows, scores


def run_group(model, group, replay, nnsight, batched):
    """Return a JSON summary and the arrays needed to recompute it."""
    ranks, rank_seconds = {}, {}
    for prompts in RANKINGS:
        start = clock()
        ranks[prompts] = rank_nodes(model, group["discovery"][:prompts])
        rank_seconds[prompts] = clock() - start
    seed = seed_for("phi2-allocation-bank-v1", group["group"])
    banks, bank_seconds = [], {}
    for prompts in RANKINGS:
        start = clock()
        banks.append(make_bank(len(ranks[prompts]), DENSITY, max(CAPS.values()), seed, ranks[prompts]))
        bank_seconds[prompts] = clock() - start

    values = np.full((len(RANKINGS), DISCOVERY, max(CAPS.values())), np.nan, dtype=np.float32)
    targets = np.zeros(DISCOVERY)
    preparation, chunk_seconds = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}
    control = []
    for i, record in enumerate(group["discovery"]):
        count = masks_needed(i)
        scored, targets[i], ready, chunks = score_prompt(model, record, [bank[:count] for bank in banks], replay)
        for b, row in enumerate(scored):
            values[b, i, :count] = row
        preparation["replay"].append(ready)
        chunk_seconds["replay"].append(chunks)
        # NNsight scores the same prompt and the same first masks of each bank as Replay.
        scored, _, ready, chunks = score_prompt(model, record, [bank[:TIMING_MASKS] for bank in banks], nnsight)
        control.append(np.stack(scored))
        preparation["nnsight"].append(ready)
        chunk_seconds["nnsight"].append(chunks)
    backend = equality(torch.from_numpy(values[:, :, :TIMING_MASKS].reshape(-1, TIMING_MASKS)),
                       torch.from_numpy(np.stack(control, axis=1).reshape(-1, TIMING_MASKS)))
    batches, batch_scores = measure_batches(
        model, group, banks[0], values[0], targets, batched, chunk_seconds["replay"])
    heads = model.config.num_attention_heads
    skipped = {f"{d:.2f}": attention_skipped(make_bank(len(ranks[2]), d, 1024, seed, ranks[2]), heads)
               for d in SKIP_DENSITIES}

    picks = []
    for b, ranking in enumerate(RANKINGS):
        for prompts, cap in CAPS.items():
            for count in GRID:
                if count <= cap:
                    picks.append({"kind": "grid", "ranking": ranking, "prompts": prompts, "masks": count,
                                  "index": choose(values[b], targets, prompts, count)})
            for arm in ARMS:
                fixed = rank_seconds[ranking] + bank_seconds[ranking] + sum(preparation[arm][:prompts])
                count, capped = affordable(prompts, fixed, *search_seconds(chunk_seconds[arm][:prompts], b))
                picks.append({"kind": arm, "ranking": ranking, "prompts": prompts, "masks": count,
                              "capped": capped, "index": choose(values[b], targets, prompts, count) if count else None})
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
               "bank_seconds": bank_seconds, "preparation_seconds": preparation, "chunk_seconds": chunk_seconds,
               "picks": picks, "native_error": error, "backend_check": backend,
               "batched_nnsight": batches, "attention_skipped": skipped,
               "qualified": bool(error <= 1e-4 and backend["qualified"])}
    return summary, {"values": values, "targets": targets, "banks": np.stack(banks), "circuits": unique,
                     **batch_scores, **outcomes}


def finish_group(summary, seconds, memory_delta):
    """Add the request cost, and fail a group that does not release its memory."""
    return {**summary, "seconds": seconds, "memory_delta": memory_delta,
            "qualified": summary["qualified"] and memory_delta <= RESTORATION_ALLOWANCE}


def failed_groups(folder):
    """List saved groups that failed a check. They are kept, and only removed by hand."""
    return [path.stem for path in sorted(folder.glob("group-*.json")) if not json.loads(path.read_bytes())["qualified"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True,
                        help="Earlier assignments, as JSON or ZIP. The run stops if any prompt repeats.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Finished groups here are kept, so a run can resume.")
    parser.add_argument("--groups", type=int, default=TEMPLATES * GROUPS_PER_TEMPLATE,
                        help="Run only the first N groups. The first 10 cover every template once.")
    args = parser.parse_args()
    spec = json.loads(args.inputs.read_bytes())
    check_assignment(spec, args.exclude)
    from nnsight import NNsight
    from transformers import AutoModelForCausalLM

    if (torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090"
            or digest(args.model / "tokenizer.json") != spec["tokenizer_sha256"]):
        raise ValueError("The GPU or tokenizer differs from the assignment.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    choices = {"inputs_sha256": digest(args.inputs), "driver_sha256": digest(__file__),
               "protocol_sha256": digest(protocol.__file__), "torch": torch.__version__}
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
            summary, arrays = run_group(model, group, replay_scorer, nnsight_scorer(tracer),
                                        {size: nnsight_scorer(tracer, size) for size in BATCHES})
            summary = finish_group(summary, *finish_request(start, allocated))
            np.savez_compressed(stem.with_suffix(".npz"), **arrays)
            save_json(stem.with_suffix(".json"), summary)
            shown = ("group", "seconds", "qualified", "native_error", "memory_delta")
            print(json.dumps({k: summary[k] for k in shown}), flush=True)
    failed = failed_groups(args.output)
    if failed:
        raise SystemExit(f"Failed checks: {', '.join(failed)}. The summary gives no verdict while these remain. "
                         "Record the cause and move their files elsewhere before running them again.")


if __name__ == "__main__":
    main()
