"""Root-owned prospective induction DEV/confirmation orchestration.

All confirmation queries require an all-model TEST seal. Saved terminal cells,
common gradients and independent native chunks are verified and reused.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from analyses import run_pythia_induction_confirmation_v1 as staged
from analyses import pythia_induction_confirmation_contracts_v1 as rules
from analyses import pythia_induction_development_v1 as development
from analyses import pythia_induction_native_audit_v1 as oracle
from analyses import pythia_induction_delegated_budget_v1 as delegated
from analyses.pythia_induction_confirmation_cache_v1 import digest, save_json
from analyses.pythia_induction_selected_backend_v1 import OwnedExecutor


ROOT, HOME, OUTPUT = staged.ROOT, staged.HOME, staged.OUTPUT


def sources():
    names = [
        "analyses/run_pythia_induction_confirmation_v1.py",
        "analyses/run_pythia_induction_workflows_v1.py",
        "analyses/prepare_pythia_induction_confirmation_v1.py",
        "analyses/pythia_induction_confirmation_contracts_v1.py",
        "analyses/pythia_induction_confirmation_cache_v1.py",
        "analyses/pythia_induction_development_v1.py",
        "analyses/pythia_induction_native_audit_v1.py",
        "analyses/pythia_induction_delegated_budget_v1.py",
        "analyses/pythia_induction_backends_v1.py",
        "analyses/pythia_induction_selected_backend_v1.py",
        "analyses/summarize_pythia_induction_confirmation_v1.py",
        "src/routing_aware_atos/pythia_conditional_bank_v1.py",
        "src/routing_aware_atos/pythia_conditional_bank_v3.py",
        "src/routing_aware_atos/pythia_selected_native_logits_v1.py",
        "tests/test_pythia_induction_confirmation_contracts_v1.py",
        "tests/test_pythia_induction_delegation_v1.py",
        "tests/test_pythia_induction_backends_cpu_v1.py",
    ]
    registration = staged.design.proposal.read(ROOT / "artifacts/pythia_compiler_study_v1/local_study_v1/registration_v1.json")
    names += list(registration["sources"])
    names += [str(path.relative_to(ROOT)) for path in (
        HOME / "design.json", HOME / "groups.json", staged.design.proposal.HOME / "inputs.json",
        staged.design.proposal.HOME / "pool.json", staged.design.proposal.HOME / "protocol.json")]
    return {Path(name).as_posix(): digest(ROOT / name) for name in sorted(set(names))}


def freeze():
    """Freeze all executable sources before even DEV backend queries."""
    staged.design.prepare()
    value = {"schema": "induction_executable_source_frame_v1", "sources_and_inputs": sources(),
        "execution_allocation": {"models": list(rules.MODELS), "DEV_grid_cells_per_model": 12,
            "DEV_qualification_contexts_per_method": 8, "qualification_masks_per_context": 14,
            "qualification_constructor_allocation": "Repeated unscored14-mask bank to1024 capacity; only original14 evaluated",
            "fixed_bank": "First discovery context,1024 candidates; native captures/controller/setup/chunk evaluation/bulk delivery/cleanup; C excluded and I shown separately",
            "fixed_search": "Both discovery contexts, first1024 candidates, selection plus original full-vector selected/heldout validation and cleanup; I+C+B",
            "fractions": [.20, .50], "fixed_repetitions": 2, "budget_attempts": 1,
            "budget_cap": rules.CAP, "budget_seconds": rules.SECONDS,
            "selected_only_executor": "Capacity1 only for independently validated winners; not a search choice",
            "all_failed_attempts_preserved": True, "TEST_queries_before_final_all_model_seal": False},
        "initialization_sessions": "Every root-owned process records its actual common DEV initializationI before timed backends. Each new cell binds that exact session receipt; completed cells retain their originalI. A separate immutable authoritative DEV-choice I remains the original sessionI even after interrupted calibration resumes; TEST never retunes choices.",
        "common_preparation": "One C per model/stage/group, including both full authoritative streams even for1024 search; phase costs explicit, not minimal1024 preparation",
        "production": "Original immutable budget.production code object in a private dependency namespace; original validation/overrun/resource/failure logic; fixed search passes cap1024 and ineffective1e12-second deadline",
        "native_cache": "Independent full-model chunks outside production; exact profile/input/source/ordered-mask equality; no oracle-based production selection",
        "statistics": {"groups": 8, "confidence": rules.CONFIDENCE, "repetitions_averaged_within_group": True},
        "no_algorithmic_novelty_claim": True}
    value = json.loads(json.dumps(value))
    path = HOME / "executable_source_frame_v1.json"
    staged.design.proposal.immutable_save(path, value)
    return path, value


def _terminal(path, identity):
    return development._existing(path, identity)


def _initialization(model, folder):
    record = staged.fixed_group("DEV", 0)["discovery"][0]
    result = staged.warm_native_initialization(model, record)
    result.update(created_utc=datetime.now(timezone.utc).isoformat(), resident_session=True)
    path = Path(folder) / "initialization_sessions" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    save_json(path, result)
    link = {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
    return {**result, "record": link}, link


def run_dev(model, environment, key, frame_path):
    folder = OUTPUT / key / "DEV"
    choices_path = folder / "choices.json"
    if choices_path.exists():
        result = staged.design.proposal.read(choices_path)
        if result["executable_source_frame_sha256"] != digest(frame_path):
            raise ValueError("Completed DEV choices have another executable frame.")
        return result
    initialization, initialization_link = _initialization(model, folder)
    choice_initialization_path = folder / "choice_initialization.json"
    if choice_initialization_path.exists():
        choice_initialization = staged.design.proposal.read(choice_initialization_path)
        if choice_initialization["executable_source_frame_sha256"] != digest(frame_path):
            raise ValueError("The authoritative DEV-choice initialization has another source frame.")
    else:
        choice_initialization = {"initialization": initialization,
                                 "executable_source_frame_sha256": digest(frame_path)}
        save_json(choice_initialization_path, choice_initialization)
    profile = staged.native_profile(environment)
    records = [record for group in staged.design.proposal.read(HOME / "groups.json")["DEV"]
               for record in group["discovery"] + group["heldout"]]
    qualifications = {method: development.qualify(model, key, profile, records, method,
                                                  folder / "qualification", OwnedExecutor,
                                                  initialization_record=initialization_link)
                      for method in rules.METHODS}
    group = staged.fixed_group("DEV", 0)
    report, arrays, cost, new = staged.ensure_common(model, environment, key, "DEV", 0)
    common = {"record": report, "arrays": arrays}
    cells = [development.calibrate(model, key, profile, group, method, chunk, common,
                                   folder / "calibration", OwnedExecutor,
                                   profile_qualified=qualifications[method]["qualified"],
                                   initialization_record=initialization_link)
             for method in rules.METHODS for chunk in rules.CHUNKS]
    choices = rules.select_dev_choices(cells, cost, choice_initialization["initialization"]["seconds"])
    complete = all(choices[workload][role] is not None for workload in ("latency", "capacity") for role in ("control", "treatment"))
    evidence_paths = (sorted((folder / "qualification").rglob("*.json"))
                      + sorted((folder / "calibration").glob("*.json"))
                      + sorted((folder / "initialization_sessions").glob("*.json")) + [choice_initialization_path])
    evidence_paths = [path for path in evidence_paths if not path.name.endswith(".attempt.json")]
    result = {"schema": "induction_DEV_choices_v1", "model": key, "choices": choices,
        "complete_eligible_choices": complete, "profile": profile, "qualification": qualifications,
        "initialization": choice_initialization["initialization"], "latest_initialization_record": initialization_link,
        "authoritative_choice_initialization": {"path": str(choice_initialization_path.relative_to(ROOT)), "sha256": digest(choice_initialization_path)},
        "common_preparation_record": {"path": str((OUTPUT / "shared_preparation" / key / "DEV" /
            (rules.key_digest(report["canonical_full_key"]) + ".json")).relative_to(ROOT)),
            "canonical_full_key": report["canonical_full_key"], "common_seconds": cost},
        "evidence": [{"path": str(path.relative_to(ROOT)), "sha256": digest(path)} for path in evidence_paths],
        "executable_source_frame_sha256": digest(frame_path), "TEST_used": False}
    save_json(choices_path, result)
    return result


def seal_test():
    frame_path, frame = freeze()
    models = {}
    for key in rules.MODELS:
        path = OUTPUT / key / "DEV/choices.json"
        result = staged.design.proposal.read(path)
        if (not result["complete_eligible_choices"] or result["TEST_used"]
                or result["executable_source_frame_sha256"] != digest(frame_path)):
            raise ValueError("An unchanged complete DEV choice frame is required for every checkpoint.")
        for evidence in result["evidence"]:
            if digest(ROOT / evidence["path"]) != evidence["sha256"]:
                raise ValueError("Completed DEV evidence changed before final seal.")
        choices = result["choices"]
        needed = {choices[workload][role]["method"] for workload in ("latency", "capacity") for role in ("control", "treatment")}
        if not all(result["qualification"][method]["qualified"] for method in needed):
            raise ValueError("A selected method lacks all8-context full-vector qualification.")
        models[key] = {"all_required_DEV_profiles_passed": True, "choices_frozen": True,
            "latency": choices["latency"], "capacity": choices["capacity"], "profile": result["profile"],
            "DEV_evidence": [{"path": str(path.relative_to(ROOT)), "sha256": digest(path)}, *result["evidence"]]}
    seal = {"status": "all_code_DEV_choices_and_profiles_frozen", "models": models,
            "sources_and_inputs": frame["sources_and_inputs"], "executable_source_frame_sha256": digest(frame_path),
            "groups_sha256": digest(HOME / "groups.json"), "design_sha256": digest(HOME / "design.json"),
            "TEST_model_queries": 0, "TEST_outputs_used": False}
    staged.design.proposal.immutable_save(HOME / "final_TEST_seal.json", seal)
    staged.require_test_seal()
    return seal


def bank_request(model, key, group, method, choice, masks, initialization, path, identity, profile):
    """A fresh fixed bank request; bank input excludes proposalC."""
    path = Path(path)
    production_path = path.with_name(path.stem + ".production.json")
    if not path.exists() and production_path.exists():
        previous = None
    else:
        previous = _terminal(path, identity)
    if previous is not None:
        return previous
    if production_path.exists():
        production = staged.design.proposal.read(production_path)
        if production["identity"] != identity or digest(ROOT / production["arrays"]) != production["arrays_sha256"]:
            raise ValueError("A completed bank production changed identity or raw outputs.")
        with np.load(ROOT / production["arrays"], allow_pickle=False) as saved:
            if not np.array_equal(saved["masks"], masks):
                raise ValueError("Preserved bank production has another exact mask bank.")
            raw = saved["contrasts"].copy()
    else:
        production, raw = _bank_production(model, group, method, choice, masks, initialization, path, identity)
        save_json(production_path, production)
    reference, check = None, None
    if production["completed"] and production["state_restored"] and production["temporary_restoration_passed"]:
        reference = oracle.references(model, key, profile, group["discovery"][0], masks)
        paired = rules.candidate_pair_qualification(np.tile(raw, (2, 1)), np.tile(reference["contrasts"], (2, 1)))
        check = {name: value for name, value in paired.items() if not isinstance(value, np.ndarray)}
        check.update(all_masks_passed=bool(paired["passed"].all()),
                     research_seconds_this_call=reference["research_seconds_this_call"],
                     reference_chunks=reference["reference_chunks"])
    result = {**production, "independent_native_audit": check,
              "qualified": bool(production["completed"] and production["state_restored"]
                and production["temporary_restoration_passed"] and check and check["all_masks_passed"]),
              "production_receipt_sha256": digest(production_path)}
    save_json(path, result)
    if not result["state_restored"] or not result["temporary_restoration_passed"]:
        raise RuntimeError("Preserved bank request failed restoration; reload before continuing.")
    if result["error"] and result["error"].get("interrupted"):
        raise KeyboardInterrupt
    return result


def _bank_production(model, group, method, choice, masks, initialization, path, identity):
    """Commit actual bank outputs before starting its independent audit."""
    import torch
    from experiments.pythia_compiler_study.cuda_reference import model_identity

    record = group["discovery"][0]
    before = model_identity(model)
    torch.cuda.synchronize()
    memory = torch.cuda.memory_allocated()
    phases = {"setup": 0., "evaluation": 0., "cleanup": 0.}
    raw = np.full(len(masks), np.nan)
    error, owner = None, None
    started = time.perf_counter()
    try:
        phase = time.perf_counter()
        owner = OwnedExecutor(model, record, method, masks[:choice["chunk"]], choice["chunk"])
        owner.prepare()
        torch.cuda.synchronize()
        phases["setup"] = time.perf_counter() - phase
        phase = time.perf_counter()
        for start in range(0, len(masks), choice["chunk"]):
            value = owner.evaluate(masks[start:start + choice["chunk"]])
            raw[start:start + choice["chunk"]] = value["contrasts"]
            del value
        torch.cuda.synchronize()
        phases["evaluation"] = time.perf_counter() - phase
    except BaseException as caught:
        error = {"type": type(caught).__name__, "message": str(caught), "interrupted": isinstance(caught, KeyboardInterrupt)}
    finally:
        phase = time.perf_counter()
        if owner is not None:
            owner.close()
        owner = None
        gc.collect()
        torch.cuda.synchronize()
        phases["cleanup"] = time.perf_counter() - phase
    elapsed = time.perf_counter() - started
    arrays = Path(path).with_suffix(".npz")
    state = model_identity(model) == before
    restored = torch.cuda.memory_allocated() <= memory + 16 * 1024**2
    development._write_arrays(arrays, {"masks": masks, "contrasts": raw})
    result = {"identity": identity, "completed": error is None, "error": error, "phases": phases,
        "measured_backend_seconds": elapsed, "shared_initialization_seconds": initialization["seconds"],
        "initialization_record": initialization["record"],
        "accounted_request_seconds": initialization["seconds"] + elapsed, "shared_preparation_C_excluded": True,
        "state_restored": state, "temporary_restoration_passed": restored,
        "arrays": str(arrays.relative_to(ROOT)), "arrays_sha256": digest(arrays)}
    return result, raw


def audited_workflow(model, key, group, method, choice, common, initialization, admission,
                     path, seal_sha, order, profile, *, workflow, fraction):
    identity = {"model": key, "group": group["group"], "method": method, "choice": choice,
        "common_key": common["record"]["canonical_full_key"], "seal_sha256": seal_sha,
        "workflow": workflow, "fraction": fraction}
    backend_path = path.with_name(path.stem + ".backend.json")
    production_path = backend_path.with_name(backend_path.stem + ".production.json")
    attempt_path = path.with_name(path.stem + ".attempt.json")
    if not path.exists() and attempt_path.exists() and production_path.exists():
        # The original production function verifies its terminal receipt/raw
        # digest before returning without execution. Resume only its unfinished
        # independent audit; the backend attempt is never repeated.
        preserved_attempt = staged.design.proposal.read(attempt_path)
        if preserved_attempt.get("identity") != identity:
            raise ValueError("The interrupted audit changed its complete workflow identity.")
        previous = None
    else:
        previous = _terminal(path, identity)
    if previous is not None:
        return previous
    actual_config = development.configuration(method, choice["chunk"])
    result = delegated.produce(model, key, "CONFIRMATION", group, method, actual_config, common,
        initialization["seconds"], admission, backend_path, seal_sha, order,
        OwnedExecutor, workflow=workflow, fraction=fraction, initialization_record=initialization["record"])
    production = result["delegated_production"]
    audit_started = time.perf_counter()
    if production is None:
        audit, audit_arrays = {"completed_pairs": 0, "independently_qualified_pairs": 0,
                              "all_pairs_passed": True, "native_selection_equal": True}, {}
    else:
        with np.load(ROOT / production["arrays"], allow_pickle=False) as raw:
            saved = {name: raw[name].copy() for name in raw.files}
        audit, audit_arrays = oracle.paired_audit(model, key, profile, group, saved["completed_masks"],
            saved["discovery_contrasts"], saved["targets"], production["selected_index"])
    audit_path = path.with_name(path.stem + ".audit.npz")
    development._write_arrays(audit_path, audit_arrays)
    audit_publication_seconds = time.perf_counter() - audit_started
    selected_valid = production is not None and (production["selected_checks_passed"]
        or (workflow == "fixed_budget" and production["completed_candidates"] == 0 and production["selected_index"] is None))
    valid = (production is not None and production["completed"] and production["state_restored"]
             and production["temporary_restoration_passed"] and selected_valid
             and audit["all_pairs_passed"] and audit["native_selection_equal"]
             and (workflow != "fixed_budget" or result["accounting"]["budget_conforms"]))
    result.update(identity=identity, independent_prefix_audit=audit, qualified_workflow=bool(valid),
        complete_independent_audit_seconds_this_call=audit_publication_seconds,
        qualified_capacity=int(audit["independently_qualified_pairs"]) if valid else 0,
        arrays=str(audit_path.relative_to(ROOT)), arrays_sha256=digest(audit_path),
        zero_policy="Common-exhausted attempts retain0; all failures/overruns retained, no successful-subset estimate")
    save_json(path, result)
    return result


def run_confirmation(model, environment, key, frame_path):
    seal = staged.require_test_seal()
    profile = staged.native_profile(environment)
    if profile != seal["models"][key]["profile"]:
        raise ValueError("The TEST native/source/device profile differs from DEV admission.")
    folder = OUTPUT / key / "CONFIRMATION"
    initialization, init_link = _initialization(model, folder)
    seal_sha = digest(HOME / "final_TEST_seal.json")
    dev = staged.design.proposal.read(OUTPUT / key / "DEV/choices.json")
    choices = seal["models"][key]
    results = []
    for group_index in range(8):
        group = staged.fixed_group("CONFIRMATION", group_index)
        report, arrays, cost, new = staged.ensure_common(model, environment, key, "CONFIRMATION", group_index)
        common = {"record": report, "arrays": arrays}
        for fraction in rules.FRACTIONS:
            masks = arrays["masks20" if fraction == .20 else "masks50"][:1024]
            arms = [(role, choices["latency"][role]) for role in ("control", "treatment")]
            for repetition in range(2):
                order = arms if (group_index + repetition) % 2 == 0 else arms[::-1]
                for role, choice in order:
                    method = choice["method"]
                    base = folder / ("group" + str(group_index)) / ("fraction" + str(fraction)) / ("rep" + str(repetition))
                    identity = {"seal_sha256": seal_sha, "group": group_index, "method": method,
                                "choice": choice, "fraction": fraction, "repetition": repetition,
                                "masks_sha256": rules.key_digest(masks.tobytes().hex())}
                    request = bank_request(model, key, group, method, choice, masks, initialization,
                                           base / (role + ".bank.json"), identity, profile)
                    admission = next(row for row in dev["choices"]["all_DEV_cells"]
                                     if row["method"] == method and row["chunk"] == choice["chunk"])
                    search = audited_workflow(model, key, group, method, choice, common, initialization, admission,
                        base / (role + ".search.json"), seal_sha, [item[1]["method"] for item in order], profile,
                        workflow="fixed_search", fraction=fraction)
                    results.append({"group": group_index, "fraction": fraction, "repetition": repetition,
                                    "role": role, "bank": request, "search": search})
        arms = [(role, choices["capacity"][role]) for role in ("control", "treatment")]
        order = arms if group_index % 2 == 0 else arms[::-1]
        for role, choice in order:
            method = choice["method"]
            admission = next(row for row in dev["choices"]["all_DEV_cells"]
                             if row["method"] == method and row["chunk"] == choice["chunk"])
            path = folder / ("group" + str(group_index)) / (role + ".budget.json")
            result = audited_workflow(model, key, group, method, choice, common, initialization, admission,
                path, seal_sha, [item[1]["method"] for item in order], profile,
                workflow="fixed_budget", fraction=.20)
            results.append({"group": group_index, "role": role, "budget": result})
    summary = {"model": key, "completed_groups": 8, "results": results,
               "initialization_session": init_link, "source_frame_sha256": digest(frame_path),
               "seal_sha256": seal_sha, "no_results_removed": True}
    from analyses.summarize_pythia_induction_confirmation_v1 import summarize
    summary["evidence"] = summarize(results, staged.design.proposal.read(HOME / "groups.json")["CONFIRMATION"])
    save_json(folder / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "DEV", "seal-TEST", "CONFIRMATION"), default="freeze")
    parser.add_argument("--model", choices=rules.MODELS)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    frame_path, frame = freeze()
    if args.stage == "freeze":
        print(json.dumps({"sources_frozen": True, "source_frame_sha256": digest(frame_path), "TEST_queries": 0}))
        return
    if args.stage == "seal-TEST":
        seal = seal_test()
        print(json.dumps({"TEST_seal_frozen": True, "models": list(seal["models"]), "TEST_queries": 0}))
        return
    if args.model is None:
        parser.error("--model is required for the selected stage")
    if args.stage == "CONFIRMATION":
        staged.require_test_seal()
    if not args.execute:
        print(json.dumps({"stage": args.stage, "model": args.model, "execution_requested": False, "model_queries": 0}))
        return
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    import torch
    from experiments.pythia_compiler_study.model import load_model
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    model, tokenizer, environment = load_model(args.model)
    environment.update(cuda_runtime=torch.version.cuda, device_capability=list(torch.cuda.get_device_capability()))
    try:
        environment["driver_device_frame"] = subprocess.check_output(
            ["rtk", "proxy", "nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader"],
            text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as error:
        environment["driver_device_frame"] = {"unavailable": type(error).__name__}
    folder = OUTPUT / args.model / args.stage
    save_json(folder / ("environment_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json"), environment)
    try:
        result = run_dev(model, environment, args.model, frame_path) if args.stage == "DEV" else run_confirmation(model, environment, args.model, frame_path)
    except BaseException as error:
        import traceback
        save_json(folder / "failures" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json"),
            {"error": {"type": type(error).__name__, "message": str(error)}, "traceback": traceback.format_exc(),
             "source_frame_sha256": digest(frame_path), "terminal_results_preserved": True})
        raise
    print(json.dumps({"stage": args.stage, "model": args.model,
                      "complete": result.get("complete_eligible_choices", result.get("completed_groups") == 8)}))


if __name__ == "__main__":
    main()
