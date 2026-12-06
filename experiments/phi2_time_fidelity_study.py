"""Compare independently timed Phi-2 search at 30, 60, and 90 seconds."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.phi2_budget_study import PROFILES, budget_search, heldout_native, native_values
from experiments.phi_compiler_study import ParallelPhi, equality, make_context, numpy, run_profile, save_json, selection
from experiments.pythia_compiler_study.inputs import seed_for


DEADLINES = (30, 60, 90)
DENSITY = .20
CAP = 8192


def order(index):
    shift = index % len(DEADLINES)
    deadlines = DEADLINES[shift:] + DEADLINES[:shift]
    if (index // len(DEADLINES)) % 2:
        deadlines = deadlines[::-1]
    return [(d, a) for position, d in enumerate(deadlines)
            for a in ((0, 1) if (index + position) % 2 == 0 else (1, 0))]


def save_production(path, group, arm, deadline, model, tracer, seed):
    row, arrays = budget_search(model, tracer, group, arm, DENSITY, seed, deadline=deadline, cap=CAP)
    row.update(group=group["group"], template=group["template"], deadline=deadline)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    save_json(path.with_suffix(".json"), row)
    print(json.dumps(row), flush=True)
    return row, arrays


def audit_group(model, tracer, group, timed, output):
    started = time.perf_counter()
    maximum = max((a for _, a in timed.values()), key=lambda d: len(d["masks"]))["masks"]
    shared = all(np.array_equal(a["masks"], maximum[:len(a["masks"])]) for _, a in timed.values())
    if len(maximum):
        canonical, targets = native_values(model, group, maximum)
    else:
        canonical, targets = np.empty((2, 0)), np.zeros(2)
    ngroup = group["group"]
    native_cache, method_cache = {}, {}
    for deadline in DEADLINES:
        outcomes = {}
        relevant = [timed[deadline, arm] for arm in (0, 1)]
        biggest = max(row["candidate_count"] for row, _ in relevant)
        to_save = {"canonical": canonical[:, :biggest], "targets": targets, "masks": maximum[:biggest]}
        for arm, (row, arrays) in enumerate(relevant):
            count, selected = row["candidate_count"], row["selected"]
            qualified = False
            if count and selected is not None:
                dc = equality(torch.from_numpy(arrays["values"]), torch.from_numpy(canonical[:, :count]))
                expected = selection(canonical[:, :count], targets)
                mask = arrays["masks"][selected:selected + 1]
                key = mask.tobytes()
                if key not in native_cache:
                    native_cache[key] = heldout_native(model, group, mask)
                expected_logits, clean = native_cache[key]
                if (arm, key) not in method_cache:
                    evaluated = []
                    for record in group["heldout"]:
                        ctx = make_context(model, record)
                        logits = run_profile(tracer, ctx, mask, PROFILES[arm], logits=True)
                        evaluated.append(numpy(logits)[0].copy())
                        del ctx, logits
                    method_cache[arm, key] = np.asarray(evaluated)
                actual = method_cache[arm, key]
                heldout = equality(torch.from_numpy(actual), torch.from_numpy(expected_logits), full=True)
                qualified = (row["production_qualified"] and shared and dc["qualified"] and heldout["qualified"]
                             and selected == expected and np.array_equal(targets, arrays["targets"]))
                to_save.update({f"heldout_method_{arm}": actual,
                                f"heldout_reference_{arm}": expected_logits, f"heldout_full_{arm}": clean})
                outcomes[str(arm)] = {"discovery": dc, "heldout": heldout, "canonical_selection": expected}
            outcomes.setdefault(str(arm), {})["qualified"] = bool(qualified)
        path = output / str(deadline)
        np.savez_compressed(path / f"group-{ngroup:02d}-reference.npz", **to_save)
        verdict = {"group": ngroup, "deadline": deadline, "same_proposal_prefix": shared,
                   "arms": outcomes, "audit_seconds": None}
        save_json(path / f"group-{ngroup:02d}-audit.json", verdict)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    save_json(output / f"group-{ngroup:02d}-shared-audit-cost.json",
              {"group": ngroup, "seconds": elapsed, "canonical_prefix": len(maximum),
               "distinct_selected_masks": len(native_cache)})
    print(f"Audited group {ngroup} across all deadlines in {elapsed:.1f} seconds.", flush=True)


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
    inputs = json.loads(args.inputs.read_text())
    if hashlib.sha256((args.model / "tokenizer.json").read_bytes()).hexdigest() != inputs["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the frozen assignment.")
    groups = inputs["groups"]
    assert len(groups) == len({g["template"] for g in groups}) == 9
    output = args.output
    output.mkdir(exist_ok=False)
    for d in DEADLINES:
        (output / str(d)).mkdir()
    start = time.perf_counter()
    original = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True,
        torch_dtype=torch.float32, attn_implementation="eager", device_map={"": 0},
    ).eval()
    save_json(output / "load.json", {"seconds": time.perf_counter() - start})
    model, tracer = ParallelPhi(original), NNsight(original.model)
    with torch.no_grad():
        pilot = inputs["pilot"]
        for deadline in (min(DEADLINES), max(DEADLINES)):
            for arm in (0, 1):
                row, _ = save_production(output / f"pilot-{deadline}-{arm}", pilot, arm, deadline,
                                         model, tracer, seed_for("phi2-curve-pilot-v1"))
                if not row["production_qualified"]:
                    save_json(output / "terminal.json", {"state": "pilot_failed", "arm": arm, "deadline": deadline})
                    return
        save_json(output / "choices.json", {"deadlines": DEADLINES, "density": DENSITY, "cap": CAP,
                                             "profiles": PROFILES, "inputs_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest()})
        for group in groups:
            ngroup = group["group"]
            seed = seed_for("phi2-curve-confirmation-v1", ngroup)
            timed = {(d, a): save_production(output / str(d) / f"group-{ngroup:02d}-arm-{a}", group,
                                           a, d, model, tracer, seed) for d, a in order(ngroup)}
            audit_group(model, tracer, group, timed, output)
    save_json(output / "terminal.json", {"state": "complete", "groups": len(groups), "deadlines": DEADLINES})


if __name__ == "__main__":
    main()
