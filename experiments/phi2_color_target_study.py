"""Compare matched circuit searches on fresh Phi-2 color copying groups."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.phi2_budget_study import NNsightReplay, PROFILES, literal_for, native_values, targets_for
from experiments.phi2_color_target_protocol import (
    DEADLINE, GROUP_COUNTS, PROMPTS, RESERVE, ROUNDS, audit_predictions, initial_bank,
    neighborhood, threshold, validation_round,
)
from experiments.phi_compiler_study import (
    CudaOps, RESTORATION_ALLOWANCE, contrast, equality, finish_request,
    make_context, numpy, run_profile, save_json, selection,
)
from experiments.pythia_compiler_study.inputs import digest, seed_for
from experiments.pythia_compiler_study.ranking import rank_nodes
from routing_aware_atos.pythia_packed_compiler_v1 import evaluate_packed


def measure_predictions(model, records, mask, *, tracer=None, arm=None):
    circuits, full, actual = [], [], []
    for record in records:
        ctx = make_context(model, record)
        full.append(numpy(ctx.clean_logits)[0].copy())
        circuits.append(numpy(literal_for(ctx, mask))[0].copy())
        if arm is not None:
            output = run_profile(tracer, ctx, mask, PROFILES[arm], logits=True)
            actual.append(numpy(output)[0].copy())
    result = {"circuit": np.stack(circuits), "full": np.stack(full)}
    if arm is not None:
        result["actual"] = np.stack(actual)
    return result


def summary(logits, records):
    return audit_predictions(logits["circuit"], logits["full"], [row["labels"][0] for row in records])


def setup_scorer(stack, tracer, ctx, example, arm):
    if arm == 0:
        executor = NNsightReplay(tracer, ctx, example)
        stack.callback(executor.close)
        return executor.evaluate
    ops = stack.enter_context(CudaOps(ctx))

    def score(batch):
        result = evaluate_packed(ctx, batch, batch=128, operator_engine=ops)
        return numpy(torch.as_tensor(result["contrasts"])).copy()

    return score


def timed_search(model, tracer, group, arm, seed):
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    start = time.perf_counter()
    ranks = rank_nodes(model, group["discovery"])
    batch = initial_bank(ranks, seed)
    seen = {np.packbits(row).tobytes() for row in batch}
    masks, values, rounds, evidence = [], [], [], {}
    validation_cache = {}
    winner, estimate = None, 8.0
    stop = "round_cap"
    with ExitStack() as stack:
        contexts = [make_context(model, record) for record in group["discovery"]]
        targets = np.asarray([targets_for(ctx) for ctx in contexts], dtype=np.float64)
        scorers = [setup_scorer(stack, tracer, ctx, batch[:1], arm) for ctx in contexts]
        for number in range(1, ROUNDS + 1):
            begun = time.perf_counter()
            if begun - start + RESERVE + 1.35 * estimate > DEADLINE:
                stop = "deadline_admission"
                break
            if winner is not None:
                center = np.concatenate(masks)[winner]
                batch = neighborhood(center, number, seed, seen)
            if not len(batch):
                stop = "neighborhood_exhausted"
                break
            masks.append(batch)
            values.append(np.stack([score(batch) for score in scorers]))
            current = np.concatenate(values, axis=1)
            if not np.isfinite(current).all():
                stop = "nonfinite"
                break
            winner = selection(current, targets)
            record = {"round": number, "count": current.shape[1], "winner": winner,
                      "start_seconds": begun - start, "admission_estimate": estimate}
            if validation_round(number):
                if winner not in validation_cache:
                    mask = np.concatenate(masks)[winner:winner + 1]
                    logits = measure_predictions(model, group["validation"], mask)
                    validation_cache[winner] = summary(logits, group["validation"])
                    evidence.update({f"validation_{winner}_{key}": value for key, value in logits.items()})
                record["validation"] = validation_cache[winner]
            torch.cuda.synchronize()
            record["end_seconds"] = time.perf_counter() - start
            rounds.append(record)
            # The first block can include lazy graph capture. Keep that cost
            # until a subsequent block has completed; include validation cost.
            estimate = max(row["end_seconds"] - row["start_seconds"] for row in (rounds[1:] or rounds))
            if record.get("validation", {}).get("agreement", -1) >= threshold(PROMPTS["validation"]):
                stop = "validation_reached"
                break
        del scorers
    discovery_checks = []
    if winner is not None:
        winner_mask = np.concatenate(masks)[winner:winner + 1]
        for i, ctx in enumerate(contexts):
            observed = torch.from_numpy(current[i, winner:winner + 1])
            expected = contrast(literal_for(ctx, winner_mask), ctx.labels)
            discovery_checks.append(equality(observed, expected))
        del ctx, observed, expected
    del contexts, stack
    seconds, delta = finish_request(start, allocated)
    qualified = bool(stop != "nonfinite" and winner is not None and seconds <= DEADLINE
                     and delta <= RESTORATION_ALLOWANCE and len(discovery_checks) == PROMPTS["discovery"]
                     and all(check["qualified"] for check in discovery_checks))
    result = {"arm": arm, "profile": PROFILES[arm], "seconds": seconds, "memory_delta": delta,
              "stop": stop, "winner": winner, "rounds": rounds, "checks": discovery_checks,
              "production_qualified": qualified}
    evidence.update(ranks=ranks, targets=targets,
                    masks=np.concatenate(masks) if masks else batch[:0],
                    values=np.concatenate(values, axis=1) if values else np.empty((len(targets), 0)))
    return result, evidence


def run_group(model, tracer, group, phase, output):
    number = group["group"]
    seed = seed_for("phi-color-target-v1", phase, number)
    group_path = output / f"{phase}-{number:02d}"
    group_path.mkdir()
    production, results = {}, {}
    for arm in ((0, 1) if number % 2 == 0 else (1, 0)):
        result, data = timed_search(model, tracer, group, arm, seed)
        np.savez_compressed(group_path / f"arm-{arm}.npz", **data)
        save_json(group_path / f"arm-{arm}.json", result)
        print(json.dumps({"phase": phase, "group": number, "arm": arm, "seconds": result["seconds"],
                          "stop": result["stop"], "qualified": result["production_qualified"]}), flush=True)
        production[arm], results[arm] = data, result

    # The untouched test is evaluated once for each returned mask, after
    # both clocks stop. The complete proposal audit is also outside the clock.
    started = time.perf_counter()
    preferred = max(production.values(), key=lambda data: len(data["masks"]))
    common = all(np.array_equal(arm["masks"], preferred["masks"][:len(arm["masks"])])
                 for arm in production.values())
    saved = {"masks": preferred["masks"]}
    gate = {"seed": seed, "same_common_prefix": common, "arms": {}}
    if common and len(preferred["masks"]):
        saved["canonical"], saved["targets"] = native_values(model, group, preferred["masks"])
    for arm, data in production.items():
        result = results[arm]
        qualified = False
        if result["winner"] is not None:
            if common:
                canonical, targets = saved["canonical"][:, :len(data["masks"])], saved["targets"]
            else:
                canonical, targets = native_values(model, group, data["masks"])
                saved[f"canonical_{arm}"], saved[f"targets_{arm}"] = canonical, targets
            mask = data["masks"][result["winner"]:result["winner"] + 1]
            test = measure_predictions(model, group["test"], mask, tracer=tracer, arm=arm)
            saved.update({f"test_{arm}_{key}": value for key, value in test.items()})
            comparison = equality(torch.from_numpy(test["actual"]), torch.from_numpy(test["circuit"]), full=True)
            discovery = equality(torch.from_numpy(data["values"]), torch.from_numpy(canonical))
            decisions = all(row["winner"] == selection(canonical[:, :row["count"]], targets)
                            for row in result["rounds"])
            qualified = bool(common and result["production_qualified"] and comparison["qualified"]
                             and discovery["qualified"] and decisions and np.array_equal(targets, data["targets"]))
            gate["arms"][str(arm)] = {"test": summary(test, group["test"]), "full_logits": comparison,
                                     "discovery": discovery, "canonical_decisions": decisions}
        gate["arms"].setdefault(str(arm), {})["qualified"] = qualified
    torch.cuda.synchronize()
    gate["audit_seconds"] = time.perf_counter() - started
    np.savez_compressed(group_path / "reference.npz", **saved)
    save_json(group_path / "reference.json", gate)
    return gate


def main():
    from nnsight import NNsight
    from transformers import AutoModelForCausalLM
    from experiments.phi_compiler_study import ParallelPhi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assignment = json.loads(args.inputs.read_bytes())
    if ("RTX 3090" not in torch.cuda.get_device_name(0)
            or digest(args.model / "tokenizer.json") != assignment["tokenizer_sha256"]):
        raise ValueError("The registered GPU or tokenizer did not match")
    groups = assignment["groups"]
    assert {key: len(rows) for key, rows in groups.items()} == GROUP_COUNTS
    assert all({role: len(group[role]) for role in PROMPTS} == PROMPTS
               for rows in groups.values() for group in rows)
    args.output.mkdir()
    started = time.perf_counter()
    native = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True,
        torch_dtype=torch.float32, attn_implementation="eager", device_map={"": 0},
    ).eval()
    save_json(args.output / "load.json", {"seconds": time.perf_counter() - started})
    model, tracer = ParallelPhi(native), NNsight(native.model)
    with torch.no_grad():
        development = [run_group(model, tracer, group, "development", args.output)
                       for group in groups["development"]]
        admitted = all(row["qualified"] for gate in development for row in gate["arms"].values())
        correct = sum(gate["arms"]["0"].get("test", {}).get("full_accuracy", 0) for gate in development)
        competent = correct >= threshold(len(development) * PROMPTS["test"])
        save_json(args.output / "development_gate.json", {"numerically_qualified": admitted,
                   "full_model_correct": correct, "full_model_competent": competent})
        if not (admitted and competent):
            save_json(args.output / "terminal.json", {"state": "development_gate_failed"})
            return
        for group in groups["confirmation"]:
            run_group(model, tracer, group, "confirmation", args.output)
    save_json(args.output / "terminal.json", {"state": "complete"})


if __name__ == "__main__":
    main()
