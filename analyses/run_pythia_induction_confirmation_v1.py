"""Staged source runner for the outcome-free induction compiler confirmation.

Preparation/cache/clock stages are explicit. TEST work is blocked until all
source, DEV-choice and numerical-profile seals exist. No registered package is
edited or silently redirected. GPU execution is delegated only after a seal.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from analyses import prepare_pythia_induction_confirmation_v1 as design
from analyses import pythia_induction_confirmation_contracts_v1 as contracts
from analyses.pythia_induction_confirmation_cache_v1 import ExactCache, save_json, digest, validate_common


HOME = design.HOME
OUTPUT = ROOT / "outputs/pythia_induction_compiler_confirmation_v1"


def native_profile(environment):
    fields = ("repository", "revision", "checkpoint_sha256", "native_implementation_sha256", "torch", "transformers",
              "gpu", "gpu_total_bytes", "cuda_runtime", "device_capability", "driver_device_frame")
    return {"environment": {name: environment.get(name) for name in fields},
            "ranking_source_sha256": digest(ROOT / "experiments/pythia_compiler_study/ranking.py"),
            "generator_source_sha256": digest(ROOT / "experiments/pythia_compiler_study/inputs.py"),
            "mixture_source_sha256": digest(ROOT / "experiments/compiler_scale/protocol.py"),
            "common_wrapper_source_sha256": digest(__file__),
            "proposal_contract_source_sha256": digest(ROOT / "analyses/pythia_induction_confirmation_contracts_v1.py"),
            "proposal_seed_namespace": "induction_confirmation_v1",
            "precision": "FP32", "attention": "eager", "tf32": False, "ranking_steps": 5}


def require_test_seal():
    path = HOME / "final_TEST_seal.json"
    if not path.exists():
        raise RuntimeError("TEST remains blocked: final code, all3 DEV choices and qualified native profiles are not sealed.")
    seal = design.proposal.read(path)
    if seal.get("status") != "all_code_DEV_choices_and_profiles_frozen" or set(seal.get("models", {})) != set(contracts.MODELS):
        raise ValueError("The final TEST seal is incomplete.")
    for name, expected in seal["sources_and_inputs"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("A source/input bound before TEST changed: " + name)
    if seal["groups_sha256"] != digest(HOME / "groups.json") or seal["design_sha256"] != digest(HOME / "design.json"):
        raise ValueError("The fixed confirmation design or grouping changed.")
    for model, record in seal["models"].items():
        if not record.get("all_required_DEV_profiles_passed") or not record.get("choices_frozen"):
            raise ValueError("A checkpoint lacks its complete DEV/profile admission: " + model)
        for workload in ("latency", "capacity"):
            choice = record[workload]
            if (choice["control"]["method"] not in contracts.CONTROLS
                    or choice["treatment"]["method"] != contracts.TREATMENT
                    or any(choice[role]["chunk"] not in contracts.CHUNKS for role in ("control", "treatment"))):
                raise ValueError("An execution choice is outside the prospective same-semantics grid.")
        for receipt in record["DEV_evidence"]:
            if digest(ROOT / receipt["path"]) != receipt["sha256"]:
                raise ValueError("A completed DEV choice/profile receipt changed.")
    return seal


def fixed_group(stage, index):
    if stage not in ("DEV", "CONFIRMATION"):
        raise ValueError("Unknown prospective stage.")
    if stage == "CONFIRMATION":
        require_test_seal()
    value = design.proposal.read(HOME / "groups.json")
    groups = value[stage]
    if not 0 <= index < len(groups) or groups[index]["group"] != index:
        raise ValueError("Unknown original-order workflow group.")
    return groups[index]


def ensure_common(model, environment, key, stage, group_index):
    """Compute each authoritative gradient/proposal stream only once."""
    group = fixed_group(stage, group_index)
    profile = native_profile(environment)
    identity = contracts.common_preparation_identity(key, stage, group, profile)
    full_key = contracts.canonical(identity)
    cache = ExactCache(OUTPUT / "shared_preparation" / key / stage)
    saved = cache.get(full_key)
    nodes = contracts.MODEL_GEOMETRY[key]["layers"] * (contracts.MODEL_GEOMETRY[key]["heads"] + 1)
    if saved is not None:
        report, arrays = saved
        cost = validate_common(report, arrays, nodes)
        return report, arrays, cost, False
    attempt = cache.path(full_key).with_name(cache.path(full_key).stem + ".attempt.json")
    if attempt.exists():
        previous = design.proposal.read(attempt)
        if previous.get("canonical_full_key") != full_key:
            raise ValueError("The preserved common-attempt key changed.")
        raise RuntimeError("A failed/interrupted common attempt is preserved. Explicit continuation classification is required; completed gradient work must not be repeated.")
    import torch
    from experiments.pythia_compiler_study.ranking import rank_nodes
    from experiments.pythia_compiler_study.cuda_reference import model_identity

    before_state = model_identity(model)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    phases, arrays = {}, {}
    journal = {"schema": "induction_common_attempt_v1", "canonical_full_key": full_key,
               "status": "in_progress", "completed_phases": phases, "partial_arrays": [],
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "retry_policy": "No automatic retry; preserve completed phase arrays and classify continuation explicitly"}
    save_json(attempt, journal)
    for name, operation in (
        ("ranking", lambda: rank_nodes(model, group["discovery"], steps=5)),
        ("proposal20_generation", lambda: contracts.proposal_stream(arrays["scores"], key, stage, group_index, .20)),
        ("proposal50_generation", lambda: contracts.proposal_stream(arrays["scores"], key, stage, group_index, .50)),
    ):
        started = time.perf_counter()
        try:
            value = operation()
            torch.cuda.synchronize()
            phases[name] = time.perf_counter() - started
            field = {"ranking": "scores", "proposal20_generation": "masks20", "proposal50_generation": "masks50"}[name]
            arrays[field] = value
            checkpoint = attempt.with_name(attempt.stem + "." + field + ".npz")
            temporary = checkpoint.with_suffix(".partial.npz")
            np.savez_compressed(temporary, value=value, canonical_full_key=np.asarray(full_key))
            temporary.replace(checkpoint)
            journal["partial_arrays"].append({"phase": name, "path": str(checkpoint.relative_to(ROOT)), "sha256": digest(checkpoint)})
            save_json(attempt, journal)
        except BaseException as error:
            journal.update(status="failed", failed_phase=name,
                           failed_phase_seconds=time.perf_counter() - started,
                           error={"type": type(error).__name__, "message": str(error)},
                           completed_cost_seconds=sum(phases.values()))
            save_json(attempt, journal)
            raise
    torch.cuda.synchronize()
    unchanged = model_identity(model) == before_state
    restored = torch.cuda.memory_allocated() <= before + 16 * 1024**2
    metadata = {"identity": identity, "completed": True, "phases": phases, "common_seconds": sum(phases.values()),
                "state_restored": unchanged, "temporary_restoration_passed": restored,
                "gradient_recomputations_for_other_backends": 0,
                "artifact_serialization_outside_C": True,
                "clock": "One measured ranking plus both proposal streams; this sameC is charged once to each backend workflow/attempt"}
    report = cache.put(full_key, arrays, metadata)
    journal.update(status="completed" if unchanged and restored else "completed_but_admission_failed",
                   completed_cost_seconds=sum(phases.values()), cache_record_sha256=digest(cache.path(full_key)))
    save_json(attempt, journal)
    if not unchanged or not restored:
        raise RuntimeError("Completed common work was preserved but failed native state/resource restoration; no backend is admitted and its gradients must not be repeated.")
    return report, arrays, validate_common(report, arrays, nodes), True


def warm_native_initialization(model, record):
    """One fixed DEV initialization, separately measured before timed arms."""
    import torch
    from experiments.pythia_compiler_study.cuda_reference import model_identity

    before = model_identity(model)
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        ids = torch.tensor([record["input_ids"]], dtype=torch.long, device=next(model.parameters()).device)
        values = model(ids, use_cache=False).logits[0, -1].detach().cpu().numpy().copy()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if not np.isfinite(values).all() or model_identity(model) != before:
        raise RuntimeError("Shared native initialization failed its original-state/finite contract.")
    return {"seconds": elapsed, "original_native_forward_calls": 1,
            "record_identity": record["identity"], "stage": "DEV",
            "scope": "Common warm-resident library initialization, not another competence result or a per-backend time deduction"}


def common_exhausted_result(common_seconds, method, initialization_seconds=0.):
    room = contracts.budget_room(common_seconds, initialization_seconds)
    if not room["common_exhausted_budget"]:
        raise ValueError("The common preparation leaves a backend budget.")
    return {"method": method, "status": "common_preparation_exhausts_budget", "completed_candidate_pairs": 0,
            "independently_qualified_candidate_pairs": 0, "selected_index": None, "backend_setup_or_evaluation_started": False,
            **contracts.accounted_time(common_seconds, 0., initialization_seconds),
            "budget_conforms": common_seconds + initialization_seconds <= contracts.SECONDS,
            "policy": "Retain this zero outcome for every method; do not filter the group"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "check-test-seal"), default="prepare")
    args = parser.parse_args()
    if "torch" in sys.modules:
        raise RuntimeError("Preparation/seal checks must not import Torch or query a model.")
    if args.stage == "prepare":
        groups, protocol = design.prepare()
        result = {"prepared": True, "groups": len(groups["CONFIRMATION"]), "status": protocol["status"], "TEST_model_queries": 0}
    else:
        seal = require_test_seal()
        result = {"TEST_sources_and_choices_sealed": True, "models": list(seal["models"]), "TEST_model_queries": 0}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
