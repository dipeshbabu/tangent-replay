"""Time one matched search per backend on each fresh Phi-2 workflow group."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.phi2_budget_study import heldout_native, native_values
from experiments.phi2_fidelity_superiority_protocol import (
    CAP, DEADLINE, DENSITY, GROUPS_PER_TEMPLATE, HELDOUT, PROFILES, TEMPLATES,
)
from experiments.phi2_time_fidelity_study import save_production
from experiments.phi_compiler_study import (
    ParallelPhi, equality, make_context, numpy, run_profile, save_json, selection,
)
from experiments.pythia_compiler_study.inputs import digest, seed_for


def audit_pair(model, tracer, group, timed, output):
    start = time.perf_counter()
    stem = f"group-{group['group']:02d}"
    largest = max((data for _, data in timed.values()), key=lambda data: len(data["masks"]))["masks"]
    shared = all(np.array_equal(data["masks"], largest[:len(data["masks"])]) for _, data in timed.values())
    canonical, targets = (native_values(model, group, largest) if len(largest)
                          else (np.empty((2, 0)), np.zeros(2)))
    saved = {"canonical": canonical, "targets": targets, "masks": largest}
    audited = {"group": group["group"], "deadline": DEADLINE, "same_proposal_prefix": shared, "arms": {}}
    heldout_references = {}
    for arm in (0, 1):
        row, data = timed[arm]
        count, index = row["candidate_count"], row["selected"]
        check = {"qualified": False}
        if count and index is not None:
            discovery = equality(torch.from_numpy(data["values"]), torch.from_numpy(canonical[:, :count]))
            winner = selection(canonical[:, :count], targets)
            mask = data["masks"][index:index + 1]
            key = mask.tobytes()
            if key not in heldout_references:
                heldout_references[key] = heldout_native(model, group, mask)
            reference, full = heldout_references[key]
            values = []
            for record in group["heldout"]:
                ctx = make_context(model, record)
                logits = run_profile(tracer, ctx, mask, PROFILES[arm], logits=True)
                values.append(numpy(logits)[0].copy())
                del ctx, logits
            evaluated = np.stack(values)
            heldout = equality(torch.from_numpy(evaluated), torch.from_numpy(reference), full=True)
            qualified = bool(row["production_qualified"] and shared and discovery["qualified"]
                             and heldout["qualified"] and winner == index and np.array_equal(targets, data["targets"]))
            check.update(qualified=qualified, discovery=discovery, heldout=heldout, canonical_selection=winner)
            saved.update({f"heldout_method_{arm}": evaluated, f"heldout_reference_{arm}": reference,
                          f"heldout_full_{arm}": full})
        audited["arms"][str(arm)] = check
    torch.cuda.synchronize()
    audited["audit_seconds"] = time.perf_counter() - start
    np.savez_compressed(output / f"{stem}-reference.npz", **saved)
    save_json(output / f"{stem}-audit.json", audited)
    print(f"Saved independent reference for {stem} in {audited['audit_seconds']:.1f} seconds", flush=True)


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
    spec = json.loads(args.inputs.read_bytes())
    if (torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090"
            or digest(args.model / "tokenizer.json") != spec["tokenizer_sha256"]):
        raise ValueError("GPU or tokenizer differs from the freeze")
    groups = spec["groups"]
    assert len(groups) == TEMPLATES * GROUPS_PER_TEMPLATE
    assert [group["group"] for group in groups] == list(range(len(groups)))
    assert all(len(group["discovery"]) == 2 and len(group["heldout"]) == HELDOUT for group in groups)
    output = args.output
    output.mkdir()
    start = time.perf_counter()
    native = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True,
        torch_dtype=torch.float32, attn_implementation="eager", device_map={"": 0},
    ).eval()
    save_json(output / "load.json", {"seconds": time.perf_counter() - start})
    model, tracer = ParallelPhi(native), NNsight(native.model)
    with torch.no_grad():
        for arm in (0, 1):
            run, _ = save_production(output / f"pilot-arm-{arm}", spec["pilot"], arm, DEADLINE,
                                     model, tracer, seed_for("phi2-fidelity-superiority-pilot-v1"))
            if not run["production_qualified"]:
                save_json(output / "terminal.json", {"state": "pilot_failed", "arm": arm})
                return
        save_json(output / "choices.json", {"deadline": DEADLINE, "density": DENSITY, "cap": CAP,
                  "profiles": PROFILES, "inputs_sha256": digest(args.inputs)})
        for group in groups:
            i = group["group"]
            seed = seed_for("phi2-fidelity-superiority-v1", i)
            order = (0, 1) if i % 2 == 0 else (1, 0)
            runs = {arm: save_production(output / f"group-{i:02d}-arm-{arm}", group, arm, DEADLINE,
                                         model, tracer, seed) for arm in order}
            audit_pair(model, tracer, group, runs, output)
    save_json(output / "terminal.json", {"state": "complete", "groups": len(groups)})


if __name__ == "__main__":
    main()
