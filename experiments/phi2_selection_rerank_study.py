"""Run the common shortlist-and-rerank workflow under one 90-second clock."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.phi2_budget_study import budget_search, heldout_native, native_values
from experiments.phi2_selection_rerank_protocol import (
    CAP, DEADLINE, DENSITY, DISCOVERY, GROUPS_PER_TEMPLATE, HELDOUT, PROFILES, SEARCH_DEADLINE,
    SELECTION, TEMPLATES, choose, discovery_losses, shortlist,
)
from experiments.phi_compiler_study import (
    LiteralReference, ParallelPhi, RESTORATION_ALLOWANCE, audit_reference, equality, finish_request,
    make_context, numpy, run_profile, save_json,
)
from experiments.pythia_compiler_study.inputs import digest, seed_for


def selection_vectors(model, records, masks, *, canonical=False):
    data, full = [], []
    for record in records:
        ctx = make_context(model, record)
        full.append(numpy(ctx.clean_logits)[0].copy())
        if canonical:
            logits = audit_reference(ctx, masks)
        else:
            literal = LiteralReference(ctx, use_graph=False)
            try:
                logits = literal.run(masks)
            finally:
                literal.close()
        data.append(numpy(logits).copy())
    return np.stack(data), np.stack(full)


def production(model, tracer, group, arm, seed, output, stem):
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    start = time.perf_counter()
    base, data = budget_search(model, tracer, group, arm, DENSITY, seed, deadline=SEARCH_DEADLINE, cap=CAP)
    selected = None
    if base["production_qualified"]:
        loss = discovery_losses(data["values"], data["targets"])
        indices = shortlist(loss)
        logits, full = selection_vectors(model, group["selection"], data["masks"][indices])
        selected = choose(indices, loss, logits, full)
        data.update(shortlist=indices, selection_logits=logits, selection_full=full)
    seconds, delta = finish_request(start, allocated)
    record = {
        "group": group["group"], "template": group["template"], "arm": arm,
        "deadline": DEADLINE, "search": base, "reranked": selected, "seconds": seconds, "memory_delta": delta,
        "production_qualified": bool(base["production_qualified"] and selected is not None
                                     and seconds <= DEADLINE and delta <= RESTORATION_ALLOWANCE),
    }
    np.savez_compressed(output / f"{stem}.npz", **data)
    save_json(output / f"{stem}.json", record)
    print(json.dumps({k: v for k, v in record.items() if k != "search"}
                     | {"candidate_count": base["candidate_count"], "search_seconds": base["seconds"]}), flush=True)
    return record, data


def audit_pair(model, tracer, group, timed, output):
    start = time.perf_counter()
    stem = f"group-{group['group']:02d}"
    masks = max((data["masks"] for _, data in timed.values()), key=len)
    shared = all(np.array_equal(data["masks"], masks[:len(data["masks"])]) for _, data in timed.values())
    values, targets = native_values(model, group, masks) if len(masks) else (np.zeros((2, 0)), np.zeros(2))
    payload = {"masks": masks, "canonical": values, "targets": targets}
    checks, cache = {}, {}
    for arm in (0, 1):
        row, data = timed[arm]
        check = {"qualified": False, "reason": "production_no_selection"}
        if row["reranked"] is not None:
            count = len(data["masks"])
            own = data["masks"]
            loss = discovery_losses(values[:, :count], targets)
            canonical_shortlist = shortlist(loss)
            indices = data["shortlist"]
            reference, clean = selection_vectors(model, group["selection"], own[indices], canonical=True)
            choice = choose(indices, loss, reference, clean)
            same_candidates = np.array_equal(np.sort(indices), np.sort(canonical_shortlist))
            discovery = equality(torch.from_numpy(data["values"]), torch.from_numpy(values[:, :count]))
            shape = (-1, reference.shape[-1])
            selection = equality(torch.from_numpy(data["selection_logits"].reshape(shape)),
                                 torch.from_numpy(reference.reshape(shape)), full=True)
            full_selection = equality(torch.from_numpy(data["selection_full"]), torch.from_numpy(clean), full=True)
            payload.update({f"selection_reference_{arm}": reference, f"selection_full_{arm}": clean})
            for tag, index in (("reranked", row["reranked"]), ("discovery", row["search"]["selected"])):
                selected = own[index:index + 1]
                key = selected.tobytes()
                if key not in cache:
                    cache[key] = heldout_native(model, group, selected)
                held, full = cache[key]
                payload[f"{tag}_heldout_{arm}"] = held
                payload[f"{tag}_full_{arm}"] = full
            selected = own[row["reranked"]:row["reranked"] + 1]
            heldout_outputs = []
            for record in group["heldout"]:
                ctx = make_context(model, record)
                heldout_outputs.append(numpy(run_profile(tracer, ctx, selected, PROFILES[arm], logits=True))[0].copy())
                del ctx
            evaluated = np.stack(heldout_outputs)
            payload[f"heldout_method_{arm}"] = evaluated
            heldout = equality(torch.from_numpy(evaluated), torch.from_numpy(payload[f"reranked_heldout_{arm}"]), full=True)
            check = {"discovery": discovery, "selection": selection, "full_selection": full_selection,
                     "heldout": heldout, "same_shortlist": bool(same_candidates), "native_winner": choice}
            check["qualified"] = bool(shared and row["production_qualified"] and same_candidates
                                      and choice == row["reranked"] and loss.argmin() == row["search"]["selected"]
                                      and np.array_equal(targets, data["targets"])
                                      and all(item["qualified"] for item in (discovery, selection, full_selection, heldout)))
        checks[str(arm)] = check
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    np.savez_compressed(output / f"{stem}-reference.npz", **payload)
    save_json(output / f"{stem}-audit.json", {"group": group["group"], "same_prefix": shared,
                                             "audit_seconds": elapsed, "arms": checks})
    print(f"Saved independent reference for {stem} in {elapsed:.1f} seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from nnsight import NNsight
    from transformers import AutoModelForCausalLM

    assignment = json.loads(args.inputs.read_bytes())
    if (torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090"
            or digest(args.model / "tokenizer.json") != assignment["tokenizer_sha256"]):
        raise ValueError("The GPU or tokenizer differs from the freeze.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    groups = assignment["groups"]
    assert len(groups) == TEMPLATES * GROUPS_PER_TEMPLATE
    assert [g["group"] for g in groups] == list(range(len(groups)))
    assert all((len(g["discovery"]), len(g["selection"]), len(g["heldout"])) == (DISCOVERY, SELECTION, HELDOUT)
               for g in groups)
    args.output.mkdir()
    start = time.perf_counter()
    native = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True,
        torch_dtype=torch.float32, attn_implementation="eager", device_map={"": 0},
    ).eval()
    save_json(args.output / "load.json", {"seconds": time.perf_counter() - start})
    model, tracer = ParallelPhi(native), NNsight(native.model)
    with torch.no_grad():
        for arm in (0, 1):
            outcome, _ = production(model, tracer, assignment["pilot"], arm, seed_for("phi-rerank-pilot-v1"),
                                    args.output, f"pilot-arm-{arm}")
            if not outcome["production_qualified"]:
                save_json(args.output / "terminal.json", {"state": "pilot_failed", "arm": arm})
                return
        save_json(args.output / "choices.json", {"deadline": DEADLINE, "search_deadline": SEARCH_DEADLINE,
                                               "density": DENSITY, "cap": CAP, "profiles": PROFILES,
                                               "inputs_sha256": digest(args.inputs)})
        for group in groups:
            i = group["group"]
            first = group["first_arm"]
            runs = {arm: production(model, tracer, group, arm, seed_for("phi-rerank-v1", i),
                                    args.output, f"group-{i:02d}-arm-{arm}") for arm in (first, 1 - first)}
            audit_pair(model, tracer, group, runs, args.output)
    save_json(args.output / "terminal.json", {"state": "complete", "groups": len(groups)})


if __name__ == "__main__":
    main()
