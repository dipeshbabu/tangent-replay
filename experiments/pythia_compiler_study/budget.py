"""Frozen fixed-budget candidate capacity with independent prefix audits."""
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from routing_aware_atos import pythia_compiler_v1 as compiler
from .execution import (HOME, OUT, ROOT, RESTORATION_ALLOWANCE, digest, errors,
                        evaluate, freeze, literal_bank, read, save, save_arrays, state_identity,
                        prepare_context, close_context)
from .inputs import MODEL_GEOMETRY, make_bank, seed_for
from .ranking import rank_nodes
from .reference import native_reference


CANONICAL_CHUNK = 64
PHASES = ("ranking", "bank_generation", "preparation", "evaluation", "selection",
          "discovery_validation", "heldout_validation", "cleanup")


@contextmanager
def phase_clock(phases, name):
    torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        yield
    finally:
        try:
            torch.cuda.synchronize()
        finally:
            phases[name] += time.perf_counter() - started


def admission_bounds(key, group, choices, inputs, chunk, methods):
    """Return a shared empirical admission prediction fixed from development."""
    development = OUT / key / "development"
    observations = []
    for method in methods:
        choice = choices[method]
        path = development / (choice["mode"] + "_b" + str(choice["batch"]) + ".json")
        record = read(path)
        if not record["qualified"]:
            raise ValueError("Budget admission requires qualified frozen development choices.")
        if digest(ROOT / record["arrays"]) != record["arrays_sha256"]:
            raise ValueError("The bound's development observations changed.")
        observations.append({"method": method, "path": str(path.relative_to(ROOT)),
                             "sha256": digest(path), "seconds": float(record["seconds"])})
    canonical_path = development / "canonical.json"
    canonical = read(canonical_path)
    if digest(ROOT / canonical["arrays"]) != canonical["arrays_sha256"]:
        raise ValueError("The development canonical observations changed.")
    development_record = inputs["tasks"]["ioi"]["development"][0]["discovery"][0]
    development_length = len(development_record["input_ids"])
    discovery_length = max(len(record["input_ids"]) for record in group["discovery"])
    validation_length = max(len(record["input_ids"])
                            for record in group["discovery"] + group["heldout"])
    discovery_scale = max(1.0, discovery_length / development_length) ** 2
    validation_scale = max(1.0, validation_length / development_length) ** 2
    discovery_count, heldout_count = len(group["discovery"]), len(group["heldout"])
    # A discovery audit evaluates one method readout plus three native forwards.
    # A held-out audit prepares and evaluates the method, then runs three native forwards.
    validation_forwards = 4 * discovery_count + 6 * heldout_count
    chunk_bound = max(0.25, 2 * chunk / 256 * discovery_count * discovery_scale
                      * max(row["seconds"] for row in observations))
    validation_reserve = max(2.0, 2.0 + 4 * validation_forwards * validation_scale
                             * float(canonical["seconds"]) / 256)
    return {"shared_chunk_seconds": chunk_bound, "validation_reserve_seconds": validation_reserve,
            "development_requests": observations,
            "canonical_development_path": str(canonical_path.relative_to(ROOT)),
            "canonical_development_sha256": digest(canonical_path),
            "canonical_256_seconds": float(canonical["seconds"]),
            "development_token_length": development_length,
            "discovery_length_scale_squared": discovery_scale,
            "validation_length_scale_squared": validation_scale,
            "validation_forward_equivalents": validation_forwards,
            "rule": "Shared chunk=max(0.25,2*(64/256)*discovery_contexts*max(chosen complete256-request seconds)*max(1,discovery_length/development_length)^2). Validation reserve=max(2,2+4*(4*discovery_contexts+6*heldout_contexts)*(canonical256 seconds/256)*max(1,validation_length/development_length)^2).",
            "interpretation": "Empirical admission predictions. Actual complete production time determines budget conformance."}


def logit_comparison(actual, expected, labels, expected_contrast):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or actual.ndim != 1:
        raise ValueError("Selected-circuit validation requires matching full vocabulary vectors.")
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    if not finite:
        return {"passed": False, "finite": False, "absolute": None,
                "scaled_infinity": None, "scaled_l2": None,
                "contrast_absolute": None, "argmax_equal": False}
    first, second = labels
    actual_contrast = float(actual[first] - actual[second])
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    absolute = float(np.max(np.abs(delta)))
    scaled_inf = absolute / max(1.0, float(np.max(np.abs(expected))))
    scaled_l2 = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(expected.astype(np.float64))))
    contrast_error = abs(actual_contrast - float(expected_contrast))
    argmax_equal = int(actual.argmax()) == int(expected.argmax())
    return {"passed": contrast_error <= 1e-4 and scaled_inf <= 1e-4 and scaled_l2 <= 1e-4 and argmax_equal,
            "finite": True, "absolute": absolute, "scaled_infinity": scaled_inf,
            "scaled_l2": scaled_l2, "contrast_absolute": contrast_error,
            "argmax_equal": argmax_equal}


def production(model, key, task, group, method, config, limits, bounds, path, registration_sha, method_order):
    """Finish or preserve one production attempt before any canonical bank audit."""
    receipt_path = path.with_name(path.stem + ".production.json")
    if receipt_path.exists():
        previous = read(receipt_path)
        if (previous["registration_sha256"] != registration_sha
                or digest(ROOT / previous["arrays"]) != previous["arrays_sha256"]):
            raise ValueError("A saved budget production attempt changed.")
        return previous
    nodes = MODEL_GEOMETRY[key]["layers"] * (MODEL_GEOMETRY[key]["heads"] + 1)
    discovery_count, heldout_count = len(group["discovery"]), len(group["heldout"])
    vocabulary = model.config.vocab_size
    cap, chunk = int(limits["candidate_cap"]), int(limits["chunk_candidates"])
    seconds = float(limits["seconds_per_method"])
    phases = {name: 0.0 for name in PHASES}
    scores = np.empty(0, dtype=np.float64)
    masks = np.empty((0, nodes), dtype=bool)
    contrasts = np.full((discovery_count, cap), np.nan)
    targets = np.full(discovery_count, np.nan)
    clean_discovery = np.full((discovery_count, vocabulary), np.nan, dtype=np.float32)
    selected_method = np.full_like(clean_discovery, np.nan)
    selected_native = np.full_like(clean_discovery, np.nan)
    heldout_method = np.full((heldout_count, vocabulary), np.nan, dtype=np.float32)
    heldout_native = np.full_like(heldout_method, np.nan)
    heldout_full = np.full_like(heldout_method, np.nan)
    objective = np.empty(0, dtype=np.float64)
    partial_masks = np.empty((0, nodes), dtype=bool)
    partial_values = np.empty((discovery_count, 0), dtype=np.float64)
    contexts, validation, chunk_records, correctness = [], [], [], []
    context = heldout_context = value = native = None
    selected = None
    completed = 0
    failure = None
    interrupted = None
    stop_reason = "candidate_cap"
    before_state = state_identity(model)
    torch.cuda.synchronize()
    before_memory = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        with phase_clock(phases, "ranking"):
            scores = rank_nodes(model, group["discovery"], steps=5)
        with phase_clock(phases, "bank_generation"):
            masks = make_bank(nodes, limits["fraction"], cap,
                              seed_for(key, task, group["group"], limits["fraction"]), scores)
        with phase_clock(phases, "preparation"):
            for index, record in enumerate(group["discovery"]):
                context = prepare_context(model, record, config["mode"])
                contexts.append(context)
                first, second = record["labels"]
                targets[index] = float((context.clean_logits[0, first] - context.clean_logits[0, second]).cpu())
                clean_discovery[index] = context.clean_logits[0].detach().cpu().numpy()
            if not np.isfinite(targets).all() or not np.isfinite(clean_discovery).all():
                raise ArithmeticError("Native discovery preparation returned nonfinite outputs.")
        while completed < cap:
            elapsed = time.perf_counter() - started
            if elapsed + bounds["shared_chunk_seconds"] + bounds["validation_reserve_seconds"] > seconds:
                stop_reason = "validation_and_chunk_reserve"
                break
            end = min(completed + chunk, cap)
            partial_masks = masks[completed:end]
            partial_values = np.full((discovery_count, end - completed), np.nan)
            chunk_started = time.perf_counter()
            with phase_clock(phases, "evaluation"):
                for index, context in enumerate(contexts):
                    value = evaluate(context, partial_masks, mode=config["mode"], batch=config["batch"])
                    partial_values[index] = value["contrasts"]
            contrasts[:, completed:end] = partial_values
            chunk_records.append({"start": completed, "end": end,
                                  "seconds": time.perf_counter() - chunk_started,
                                  "admission_bound_seconds": bounds["shared_chunk_seconds"],
                                  "elapsed_seconds": time.perf_counter() - started})
            completed = end
            partial_masks = np.empty((0, nodes), dtype=bool)
            partial_values = np.empty((discovery_count, 0), dtype=np.float64)
        if completed:
            with phase_clock(phases, "selection"):
                if not np.isfinite(contrasts[:, :completed]).all():
                    raise ArithmeticError("A completed candidate prefix contains nonfinite contrasts.")
                objective = np.mean((contrasts[:, :completed] - targets[:, None]) ** 2, axis=0)
                selected = int(np.argmin(objective))
            with phase_clock(phases, "discovery_validation"):
                for index, (record, context) in enumerate(zip(group["discovery"], contexts)):
                    value = evaluate(context, masks[selected:selected + 1], mode=config["mode"],
                                     batch=config["batch"], return_logits=True)
                    native = native_reference(model, record, masks[selected:selected + 1], return_logits=True)
                    selected_method[index] = value["logits"][0].numpy()
                    selected_native[index] = native["logits"][0].numpy()
                    check = logit_comparison(selected_method[index], selected_native[index],
                                             record["labels"], native["contrasts"][0])
                    check["stage"], check["context"] = "discovery", index
                    check["bank_selected_contrast"] = errors([contrasts[index, selected]], native["contrasts"])
                    check["passed"] = check["passed"] and check["bank_selected_contrast"]["passed"]
                    validation.append(check)
            with phase_clock(phases, "heldout_validation"):
                for index, record in enumerate(group["heldout"]):
                    heldout_context = prepare_context(model, record, config["mode"])
                    value = evaluate(heldout_context, masks[selected:selected + 1], mode=config["mode"],
                                     batch=config["batch"], return_logits=True)
                    native = native_reference(model, record, masks[selected:selected + 1], return_logits=True)
                    heldout_method[index] = value["logits"][0].numpy()
                    heldout_native[index] = native["logits"][0].numpy()
                    heldout_full[index] = native["full_logits"].numpy()
                    check = logit_comparison(heldout_method[index], heldout_native[index],
                                             record["labels"], native["contrasts"][0])
                    check["stage"], check["context"] = "heldout", index
                    validation.append(check)
                    target = int(record["labels"][0])
                    correctness.append({"selected": int(heldout_native[index].argmax()) == target,
                                        "method": int(heldout_method[index].argmax()) == target,
                                        "full": int(heldout_full[index].argmax()) == target,
                                        "target": target})
                    close_context(heldout_context)
                    heldout_context = None
        else:
            stop_reason = "zero_completed_chunks"
    except (Exception, KeyboardInterrupt) as error:
        failure = {"type": type(error).__name__, "message": str(error)}
        stop_reason = "production_exception"
        if isinstance(error, KeyboardInterrupt):
            interrupted = error
    finally:
        with phase_clock(phases, "cleanup"):
            close_context(heldout_context)
            for owned_context in reversed(contexts):
                close_context(owned_context)
            owned_context = None
            context = heldout_context = value = native = None
            contexts.clear()
            gc.collect()
            torch.cuda.synchronize()
        after_state = state_identity(model)
        after_memory = torch.cuda.memory_allocated()
    elapsed = time.perf_counter() - started
    arrays_path = path.with_suffix(".npz")
    save_arrays(arrays_path, masks=masks, completed_masks=masks[:completed], scores=scores,
                discovery_contrasts=contrasts[:, :completed], targets=targets, objective=objective,
                full_discovery_logits=clean_discovery,
                selected_discovery_method_logits=selected_method, selected_discovery_native_logits=selected_native,
                heldout_method_logits=heldout_method, heldout_native_logits=heldout_native,
                full_heldout_logits=heldout_full,
                partial_chunk_masks=partial_masks, partial_chunk_contrasts=partial_values,
                selected_mask=masks[selected] if selected is not None else np.empty(0, dtype=bool))
    selected_checks_passed = (selected is not None and len(validation) == discovery_count + heldout_count
                              and all(row["passed"] for row in validation))
    result = {"schema": "pythia_budget_production_v1", "model": key, "task": task,
              "group": group["group"], "method": method, "mode": config["mode"], "batch": config["batch"],
              "execution_order": list(method_order),
              "registration_sha256": registration_sha, "limits": limits, "admission": bounds,
              "seconds": elapsed, "phases": phases, "chunks": chunk_records,
              "completed_candidates": completed, "cap_hit": completed == cap,
              "selected_index": selected, "selected_objective": float(objective[selected]) if selected is not None else None,
              "selected_native_checks": validation, "selected_checks_passed": selected_checks_passed,
              "correctness": correctness, "stop_reason": stop_reason, "error": failure,
              "completed": failure is None, "attempt_finalized": True,
              "budget_conforms": elapsed <= seconds,
              "temporary_restoration_passed": after_memory <= before_memory + RESTORATION_ALLOWANCE,
              "state_restored": after_state == before_state,
              "before_allocated_bytes": before_memory, "after_allocated_bytes": after_memory,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path),
              "boundary": "Five-step ranking, complete bank construction, fresh discovery captures, cached-context chunk evaluation, selection, independent selected discovery and held-out validation, synchronization and cleanup. Artifact serialization and canonical prefix audit are outside this production timer."}
    save(receipt_path, result)
    if interrupted is not None:
        raise interrupted
    if not result["state_restored"] or not result["temporary_restoration_passed"]:
        raise RuntimeError("The failed production attempt is preserved. Reload the pinned model before further queries because restoration failed.")
    return result


def canonical_input_identity(record):
    return {name: list(map(int, record[name])) for name in ("input_ids", "donor_input_ids", "labels")}


def canonical_chunk_identity(record, masks):
    masks = np.asarray(masks)
    if masks.ndim != 2 or not 1 <= len(masks) <= CANONICAL_CHUNK:
        raise ValueError("A common canonical chunk must contain between one and 64 masks.")
    if not np.all((masks == 0) | (masks == 1)):
        raise ValueError("Canonical masks must contain binary inclusion bits.")
    masks = np.ascontiguousarray(masks, dtype=bool)
    identity = canonical_input_identity(record)
    input_bytes = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    shape_bytes = json.dumps(list(masks.shape), separators=(",", ":")).encode()
    mask_sha = hashlib.sha256(masks.tobytes()).hexdigest()
    content_sha = hashlib.sha256(input_bytes + b"\0" + shape_bytes + b"\0" + masks.tobytes()).hexdigest()
    return masks, identity, hashlib.sha256(input_bytes).hexdigest(), mask_sha, content_sha


def verified_canonical_source(prefix, identity):
    """Read a literal source after checking its identity and exact array digest."""
    prefix = Path(prefix)
    json_path = prefix.parent / (prefix.name + ".json")
    value = read(json_path)
    if value.get("input_identity") != identity:
        raise ValueError("A canonical source has different exact input token identities.")
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    if value.get("input_identity_sha256") != hashlib.sha256(encoded).hexdigest():
        raise ValueError("A canonical source input-identity digest changed.")
    arrays_path = ROOT / value["arrays"]
    if arrays_path.resolve() != (prefix.parent / (prefix.name + ".npz")).resolve():
        raise ValueError("A canonical source points to an unexpected array file.")
    if digest(arrays_path) != value["arrays_sha256"]:
        raise ValueError("Canonical source arrays changed.")
    with np.load(arrays_path, allow_pickle=False) as arrays:
        masks = arrays["masks"].copy()
        contrasts = arrays["contrasts"].copy()
        full_logits = arrays["full_logits"].copy()
    if masks.ndim != 2 or contrasts.shape != (len(masks),) or value["candidate_count"] != len(masks):
        raise ValueError("Canonical source mask and contrast shapes differ.")
    source = {"record": str(json_path.relative_to(ROOT)), "record_sha256": digest(json_path),
              "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": value["arrays_sha256"],
              "original_source_seconds": float(value["seconds"]),
              "original_source_candidates": len(masks),
              "cost_scope": "Entire original source; deduplicate repeated references by source record hash"}
    return masks, contrasts, full_logits, source


def verified_common_chunk(prefix, record, expected_masks):
    masks, identity, input_sha, mask_sha, content_sha = canonical_chunk_identity(record, expected_masks)
    path = prefix.with_suffix(".json")
    value = read(path)
    if (value.get("input_identity") != identity or value.get("input_identity_sha256") != input_sha
            or value.get("mask_sha256") != mask_sha or value.get("chunk_identity") != content_sha):
        raise ValueError("A common canonical chunk identity differs from its requested computation.")
    arrays_path = ROOT / value["arrays"]
    if arrays_path.resolve() != prefix.with_suffix(".npz").resolve():
        raise ValueError("A common canonical chunk points to unexpected arrays.")
    if digest(arrays_path) != value["arrays_sha256"]:
        raise ValueError("A common canonical chunk's immutable arrays changed.")
    with np.load(arrays_path, allow_pickle=False) as arrays:
        actual_masks = arrays["masks"].copy()
        contrasts = arrays["contrasts"].copy()
        full_logits = arrays["full_logits"].copy()
    if not np.array_equal(actual_masks, masks) or contrasts.shape != (len(masks),):
        raise ValueError("A common chunk's exact masks differ despite its content-address key.")
    covered = np.zeros(len(masks), dtype=bool)
    if value["full_logits_source_record"] not in {source["record"] for source in value["provenance"]}:
        raise ValueError("A common chunk's clean readout has no recorded canonical source.")
    expected_costs = {}
    for source in value["provenance"]:
        source_path = ROOT / source["record"]
        if digest(source_path) != source["record_sha256"]:
            raise ValueError("A common chunk's canonical source record changed.")
        source_masks, source_values, source_full, actual_source = verified_canonical_source(source_path.with_suffix(""), identity)
        if any(actual_source[name] != source[name] for name in actual_source):
            raise ValueError("A common chunk's source identity or original cost changed.")
        expected_costs[actual_source["record_sha256"]] = actual_source
        source_start, source_end = source["source_slice"]
        target_start, target_end = source["chunk_slice"]
        if (not 0 <= source_start <= source_end <= len(source_masks)
                or not 0 <= target_start <= target_end <= len(masks)
                or source_end - source_start != target_end - target_start
                or covered[target_start:target_end].any()):
            raise ValueError("A common canonical chunk has invalid or overlapping provenance slices.")
        if (not np.array_equal(source_masks[source_start:source_end], masks[target_start:target_end])
                or not np.array_equal(source_values[source_start:source_end], contrasts[target_start:target_end], equal_nan=True)):
            raise ValueError("A common chunk differs from its exact canonical source slice.")
        if source["record"] == value["full_logits_source_record"] and not np.array_equal(full_logits, source_full, equal_nan=True):
            raise ValueError("A common chunk's clean readout differs from its recorded source.")
        covered[target_start:target_end] = True
    if not covered.all():
        raise ValueError("A common canonical chunk has unproven output rows.")
    if value["original_source_costs"] != list(expected_costs.values()):
        raise ValueError("A common chunk's original source cost provenance changed.")
    return contrasts, value


def canonical_chunk(model, record, masks, folder, start, parent_prefix, reference_profile="eager"):
    """Publish one immutable common chunk, or reuse its exact proven contents."""
    from filelock import FileLock

    masks, identity, input_sha, mask_sha, content_sha = canonical_chunk_identity(record, masks)
    pool = Path(folder) / "budget_canonical_chunks"
    pool.mkdir(parents=True, exist_ok=True)
    prefix = pool / ("chunk_" + content_sha)
    with FileLock(str(prefix) + ".lock"):
        if prefix.with_suffix(".json").exists():
            values, value = verified_common_chunk(prefix, record, masks)
            return values, {"record": str(prefix.with_suffix(".json").relative_to(ROOT)),
                            "sha256": digest(prefix.with_suffix(".json")), "cache_reused": True,
                            "chunk_identity": content_sha, "new_native_seconds": 0.0,
                            "new_native_candidate_evaluations": 0, "reused_candidate_evaluations": len(masks),
                            "provenance": value["provenance"],
                            "original_source_costs": value["original_source_costs"]}
        provenance = []
        values = np.empty(len(masks), dtype=np.float64)
        reused = 0
        full_logits = None
        parent_prefix = Path(parent_prefix)
        if (parent_prefix.parent / (parent_prefix.name + ".json")).exists():
            parent_masks, parent_values, parent_full, source = verified_canonical_source(parent_prefix, identity)
            available = max(0, min(len(masks), len(parent_masks) - start))
            if available and parent_masks.shape[1:] == masks.shape[1:]:
                equal = np.all(parent_masks[start:start + available] == masks[:available], axis=1)
                differences = np.flatnonzero(~equal)
                reused = int(differences[0]) if len(differences) else available
            if reused:
                full_logits = parent_full
                values[:reused] = parent_values[start:start + reused]
                provenance.append(dict(source, kind="confirmation_slice", source_slice=[start, start + reused],
                                       chunk_slice=[0, reused]))
        new_native_seconds = 0.0
        new_native_count = 0
        if reused < len(masks):
            native_prefix = pool / ("native_" + content_sha + "_" + str(reused))
            existed = native_prefix.with_suffix(".json").exists()
            if not existed:
                _, execution = literal_bank(model, record, masks[reused:], native_prefix,
                                            reference_profile=reference_profile)
                new_native_seconds = float(execution["seconds"])
                new_native_count = len(masks) - reused
            native_masks, native_values, native_full, source = verified_canonical_source(native_prefix, identity)
            if not np.array_equal(native_masks, masks[reused:]):
                raise ValueError("A cached native remainder has different exact masks.")
            values[reused:] = native_values
            if full_logits is None:
                full_logits = native_full
            provenance.append(dict(source, kind="native_execution", source_slice=[0, len(native_masks)],
                                   chunk_slice=[reused, len(masks)]))
        arrays_path = prefix.with_suffix(".npz")
        save_arrays(arrays_path, masks=masks, contrasts=values, full_logits=full_logits)
        sources = {source["record_sha256"]: {name: source[name] for name in (
            "record", "record_sha256", "arrays", "arrays_sha256", "original_source_seconds",
            "original_source_candidates", "cost_scope")} for source in provenance}
        value = {"schema": "pythia_common_canonical_chunk_v1", "input_identity": identity,
                 "input_identity_sha256": input_sha, "chunk_identity": content_sha,
                 "mask_sha256": mask_sha, "candidate_count": len(masks), "provenance": provenance,
                 "seconds": new_native_seconds, "creation_new_native_seconds": new_native_seconds,
                 "creation_new_native_candidate_evaluations": new_native_count,
                 "full_logits_source_record": provenance[0]["record"],
                 "original_source_costs": list(sources.values()),
                 "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path),
                 "immutability": "Published common records and arrays are never rewritten on reuse"}
        save(prefix.with_suffix(".json"), value)
        # Exact comparisons supplement the content-addressed lookup before publication is used.
        values, value = verified_common_chunk(prefix, record, masks)
        return values, {"record": str(prefix.with_suffix(".json").relative_to(ROOT)),
                        "sha256": digest(prefix.with_suffix(".json")), "cache_reused": False,
                        "chunk_identity": content_sha, "new_native_seconds": new_native_seconds,
                        "new_native_candidate_evaluations": new_native_count,
                        "reused_candidate_evaluations": len(masks) - new_native_count,
                        "provenance": provenance, "original_source_costs": value["original_source_costs"]}


def canonical_audit(model, group, production_record, path, reference_profile="eager"):
    """Audit all completed candidates at native batch one, outside production."""
    target = path.with_name(path.stem + "_canonical.json")
    if target.exists():
        previous = read(target)
        if (previous["production_arrays_sha256"] != production_record["arrays_sha256"]
                or digest(ROOT / previous["arrays"]) != previous["arrays_sha256"]):
            raise ValueError("A completed canonical prefix audit changed.")
        return previous
    if digest(ROOT / production_record["arrays"]) != production_record["arrays_sha256"]:
        raise ValueError("The production observations changed before canonical auditing.")
    with np.load(ROOT / production_record["arrays"], allow_pickle=False) as arrays:
        masks = arrays["completed_masks"].copy()
        observed = arrays["discovery_contrasts"].copy()
    canonical = np.full_like(observed, np.nan)
    rows, chunks = [], []
    failure = None
    sessions_path = path.with_name(path.stem + "_canonical_sessions.json")
    sessions = read(sessions_path) if sessions_path.exists() else []
    started = time.perf_counter()
    before_state = state_identity(model)
    torch.cuda.synchronize()
    before_memory = torch.cuda.memory_allocated()
    try:
        for index, record in enumerate(group["discovery"]):
            parent = path.parent / ("canonical_0.2" if index == 0 else "canonical_second_0.2")
            for start in range(0, len(masks), CANONICAL_CHUNK):
                end = min(start + CANONICAL_CHUNK, len(masks))
                values, report = canonical_chunk(model, record, masks[start:end], path.parent, start, parent,
                                                 reference_profile=reference_profile)
                canonical[index, start:end] = values
                chunks.append(dict(report, discovery_context=index, start=start, end=end,
                                   native_seconds=report["new_native_seconds"]))
            if len(masks):
                rows.append(errors(observed[index], canonical[index]))
        if not len(masks):
            rows.append({"passed": False, "finite": False, "reason": "zero_completed_candidates"})
    except KeyboardInterrupt as error:
        failure = {"type": type(error).__name__, "message": str(error)}
        raise
    except Exception as error:
        failure = {"type": type(error).__name__, "message": str(error)}
    finally:
        gc.collect()
        torch.cuda.synchronize()
        restored = torch.cuda.memory_allocated() <= before_memory + RESTORATION_ALLOWANCE
        unchanged = state_identity(model) == before_state
        arrays_path = target.with_suffix(".npz")
        save_arrays(arrays_path, masks=masks, observed_contrasts=observed, canonical_contrasts=canonical)
        session = {"seconds": time.perf_counter() - started, "canonical_chunks_available": len(chunks),
                   "new_native_seconds": sum(row["new_native_seconds"] for row in chunks),
                   "new_native_candidate_evaluations": sum(row["new_native_candidate_evaluations"] for row in chunks),
                   "reused_candidate_evaluations": sum(row["reused_candidate_evaluations"] for row in chunks),
                   "error": failure}
        sessions.append(session)
        save(sessions_path, sessions)
    result = {"schema": "pythia_budget_canonical_prefix_v1",
              "production_arrays_sha256": production_record["arrays_sha256"],
              "reference": "Independent original full-model interventions at native batch one",
              "candidate_count": len(masks), "discovery_contexts": len(group["discovery"]),
              "comparisons": rows, "chunks": chunks, "error": failure,
              "completed": failure is None,
              "research_seconds": sum(row["seconds"] for row in sessions), "research_sessions": sessions,
              "new_native_seconds": sum(row.get("new_native_seconds", 0.0) for row in sessions),
              "new_native_candidate_evaluations": sum(row.get("new_native_candidate_evaluations", 0) for row in sessions),
              "reused_candidate_evaluations": sum(row.get("reused_candidate_evaluations", 0) for row in sessions),
              "final_session_reused_candidate_evaluations": sum(row["reused_candidate_evaluations"] for row in chunks),
              "temporary_restoration_passed": restored, "state_restored": unchanged,
              "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path)}
    result["passed"] = (len(masks) > 0 and failure is None and len(rows) == len(group["discovery"])
                        and all(row["passed"] for row in rows) and restored and unchanged)
    save(target, result)
    return result


def run_budget(model, key, inputs):
    registration = freeze()
    registration_path = HOME / "registration_v1.json"
    registration_sha = digest(registration_path)
    module_name = str(Path(__file__).resolve().relative_to(ROOT))
    if registration["sources"].get(module_name) != digest(__file__):
        raise ValueError("The fixed-budget module must be bound by the frozen registration.")
    if registration["inputs_sha256"] != digest(HOME / "inputs.json") or read(HOME / "inputs.json") != inputs:
        raise ValueError("The fixed-budget inputs differ from the frozen allocation.")
    limits = registration["design"]["fixed_budget"]
    if (limits["seconds_per_method"] != 60 or limits["fraction"] != .20
            or limits["candidate_cap"] not in (4096, 16384) or limits["chunk_candidates"] != 64):
        raise ValueError("The registration differs from the declared fixed-budget design.")
    choices = dict(registration["development_choices"][key])
    method_names = tuple(limits.get("methods", ("native", "compiled")))
    if method_names not in (("native", "compiled"), ("native", "compiled", "shared")):
        raise ValueError("The frozen budget methods must name the primary pair and an optional shared extension.")
    if "shared" in method_names and "shared" not in choices:
        choices["shared"] = choices.get("all_modes", {}).get("shared")
    if any(not choices.get(method) for method in method_names):
        raise ValueError("Every prospectively included method requires a qualified development choice.")
    results = []
    for task in ("ioi", "colors"):
        for group in inputs["tasks"][task]["confirmation"]:
            folder = OUT / key / task / ("group_" + str(group["group"]).zfill(2))
            folder.mkdir(parents=True, exist_ok=True)
            bounds = admission_bounds(key, group, choices, inputs, limits["chunk_candidates"], method_names)
            offset = group["group"] % len(method_names)
            methods = method_names[offset:] + method_names[:offset]
            if len(method_names) == 3 and (group["group"] // len(method_names)) % 2:
                methods = tuple(reversed(methods))
            pending = {}
            for method in methods:
                path = folder / ("budget_" + method + ".json")
                if path.exists():
                    result = read(path)
                    if (result["registration_sha256"] != registration_sha
                            or digest(ROOT / result["arrays"]) != result["arrays_sha256"]
                            or digest(ROOT / result["canonical_arrays"]) != result["canonical_arrays_sha256"]):
                        raise ValueError("A completed fixed-budget result changed.")
                    results.append(result)
                    continue
                pending[method] = production(model, key, task, group, method, choices[method], limits,
                                             bounds, path, registration_sha, methods)
            # Keep paired production requests adjacent. Canonical research audits
            # follow the complete group of prospectively included methods.
            for method in methods:
                if method not in pending:
                    continue
                path = folder / ("budget_" + method + ".json")
                record = pending[method]
                audit = canonical_audit(model, group, record, path,
                                        reference_profile=registration.get("canonical_audit_profile", "eager"))
                result = dict(record, schema="pythia_fixed_budget_v1", canonical_comparison=audit,
                              canonical_arrays=audit["arrays"], canonical_arrays_sha256=audit["arrays_sha256"],
                              canonical_research_seconds=audit["research_seconds"])
                result["completed"] = record["completed"] and audit["completed"]
                result["qualified"] = (record["completed_candidates"] > 0 and record["error"] is None
                                       and record["budget_conforms"] and record["selected_checks_passed"]
                                       and record["temporary_restoration_passed"] and record["state_restored"]
                                       and audit["passed"])
                result["qualified_candidates"] = record["completed_candidates"] if result["qualified"] else 0
                result["successful_subset_population_inference"] = False
                save(path, result)
                results.append(result)
                print("fixed budget", key, task, group["group"], method,
                      record["completed_candidates"], round(record["seconds"], 3), result["qualified"], flush=True)
    return results
