"""Prospective DEV qualification and common phase-rate calibration.

All model imports are deferred to root-owned execution. TEST records are never
read by these routines. Unfavorable and failed cells remain terminal evidence.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
from pathlib import Path
import time

import numpy as np

from analyses import pythia_induction_confirmation_contracts_v1 as rules
from analyses.pythia_induction_confirmation_cache_v1 import digest, save_json
from analyses import pythia_induction_native_audit_v1 as oracle


ROOT = Path(__file__).resolve().parents[1]


def configuration(method, chunk):
    if method not in rules.METHODS or chunk not in rules.CHUNKS:
        raise ValueError("Unknown prospective execution family/chunk.")
    return {"method": method, "chunk": int(chunk), "batch": 128 if method == "packed_graph_shared" else 1}


def qualification_masks(key, index):
    geometry = rules.MODEL_GEOMETRY[key]
    nodes = geometry["layers"] * (geometry["heads"] + 1)
    rng = np.random.default_rng(rules.seed_for("induction_qualification_v1", key, index))
    masks = [np.ones(nodes, bool), np.zeros(nodes, bool)]
    for fraction in (.05, .10, .20, .50):
        for _ in range(3):
            mask = np.zeros(nodes, bool)
            mask[rng.choice(nodes, max(1, round(nodes * fraction)), replace=False)] = True
            masks.append(mask)
    return np.asarray(masks)


def _write_arrays(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _existing(path, identity):
    import json
    path = Path(path)
    if path.exists():
        value = json.loads(path.read_bytes())
        if value["identity"] != identity:
            raise ValueError("A terminal DEV cell changed source/input identity.")
        if value.get("arrays") and digest(ROOT / value["arrays"]) != value["arrays_sha256"]:
            raise ValueError("A completed DEV array changed.")
        return value
    attempt = path.with_name(path.stem + ".attempt.json")
    if attempt.exists():
        raise RuntimeError("An incomplete/failed DEV attempt is preserved; classify continuation before any repeat.")
    save_json(attempt, {"identity": identity, "status": "in_progress"})
    return None


def qualify(model, key, profile, records, method, folder, executor_type, *, initialization_record=None):
    """All8 DEV contexts; exact native14 vectors plus resident accessor14."""
    if len(records) != 8 or any(record["stage"] != "DEV" for record in records):
        raise ValueError("Numerical qualification may use only all8 exposed DEV records.")
    import torch
    from experiments.pythia_compiler_study.cuda_reference import model_identity
    from experiments.pythia_compiler_study.budget import logit_comparison

    rows = []
    for index, record in enumerate(records):
        path = Path(folder) / method / (str(index) + ".json")
        identity = {"profile": profile, "record": record, "method": method, "capacity": 1024,
                    "source_sha256": digest(__file__), "oracle_sha256": digest(oracle.__file__)}
        previous = _existing(path, identity)
        if previous is not None:
            rows.append(previous)
            continue
        masks = qualification_masks(key, index)
        native = oracle.references(model, key, profile, record, masks, full=True)
        owner, error, comparisons, raw = None, None, [], {}
        before = model_identity(model)
        torch.cuda.synchronize()
        memory = torch.cuda.memory_allocated()
        started = time.perf_counter()
        try:
            allocation = np.tile(masks, (int(np.ceil(1024 / len(masks))), 1))[:1024]
            owner = executor_type(model, record, method, allocation, 1024)
            owner.prepare()
            value = owner.evaluate(masks)
            raw["method_contrasts"] = np.asarray(value["contrasts"], dtype=np.float64)
            raw["method_logits"] = np.empty_like(native["logits"])
            for selected, mask in enumerate(masks):
                result = owner.selected(mask)
                raw["method_logits"][selected] = np.asarray(result["logits"])[0]
                comparison = logit_comparison(raw["method_logits"][selected], native["logits"][selected],
                                              record["labels"], native["contrasts"][selected])
                comparison.update(mask=selected, contrast_bank_error=abs(raw["method_contrasts"][selected] - native["contrasts"][selected]))
                comparison["passed"] &= comparison["contrast_bank_error"] <= 1e-4
                comparisons.append(comparison)
                del result
            del value
        except BaseException as caught:
            error = {"type": type(caught).__name__, "message": str(caught)}
            if isinstance(caught, KeyboardInterrupt):
                error["interrupted"] = True
        finally:
            if owner is not None:
                owner.close()
            owner = None
            gc.collect()
            torch.cuda.synchronize()
        raw.update(masks=masks, reference_logits=native["logits"], reference_contrasts=native["contrasts"])
        arrays = path.with_suffix(".npz")
        _write_arrays(arrays, raw)
        result = {"identity": identity, "completed": error is None, "error": error,
                  "initialization_record": initialization_record,
                  "comparison": comparisons, "offline_qualification_seconds": time.perf_counter() - started,
                  "native_research_seconds_this_call": native["research_seconds_this_call"],
                  "reference_chunks": native["reference_chunks"],
                  "state_restored": model_identity(model) == before,
                  "temporary_restoration_passed": torch.cuda.memory_allocated() <= memory + 16 * 1024**2,
                  "arrays": str(arrays.relative_to(ROOT)), "arrays_sha256": digest(arrays), "TEST_used": False}
        result["qualified"] = bool(error is None and len(comparisons) == 14 and all(row["passed"] for row in comparisons)
                                   and result["state_restored"] and result["temporary_restoration_passed"])
        save_json(path, result)
        rows.append(result)
        if not result["state_restored"] or not result["temporary_restoration_passed"]:
            raise RuntimeError("Preserved DEV qualification failed restoration; reload the pinned model before further work.")
        if error and error.get("interrupted"):
            raise KeyboardInterrupt
    return {"method": method, "qualified": len(rows) == 8 and all(row["qualified"] for row in rows),
            "contexts": rows, "TEST_used": False}


def calibrate(model, key, profile, group, method, chunk, common, folder, executor_type, *,
              profile_qualified, initialization_record=None):
    """Commit completed timing evidence before its independently resumed audit."""
    path = Path(folder) / (method + "_c" + str(chunk) + ".json")
    production_path = path.with_name(path.stem + ".production.json")
    if path.exists():
        identity = {"profile": profile, "group": group, "method": method, "chunk": chunk,
                    "common_key": common["record"]["canonical_full_key"], "source_sha256": digest(__file__)}
        return _existing(path, identity)
    if production_path.exists():
        import json
        measured = json.loads(production_path.read_bytes())
        expected = {"profile": profile, "group": group, "method": method, "chunk": chunk,
                    "common_key": common["record"]["canonical_full_key"], "source_sha256": digest(__file__)}
        if measured["identity"] != expected or digest(ROOT / measured["arrays"]) != measured["arrays_sha256"]:
            raise ValueError("A completed calibration timing packet changed.")
    else:
        measured = _calibrate_new(model, key, profile, group, method, chunk, common, folder, executor_type,
                                  profile_qualified=profile_qualified, initialization_record=initialization_record)
        if path.exists():
            return measured
    with np.load(ROOT / measured["arrays"], allow_pickle=False) as saved:
        raw = {name: saved[name].copy() for name in saved.files}
    research, audit_arrays = {}, {}
    audit_started = time.perf_counter()
    if measured["production_checks_passed"]:
        research, audit_arrays = oracle.paired_audit(model, key, profile, group, raw["masks"], raw["contrasts"],
                                                    raw["targets"], measured["selected_index"])
    audit_path = path.with_name(path.stem + ".audit.npz")
    _write_arrays(audit_path, audit_arrays)
    result = {**measured, "independent_audit": research,
              "audit_arrays": str(audit_path.relative_to(ROOT)), "audit_arrays_sha256": digest(audit_path),
              "complete_audit_seconds_this_call": time.perf_counter() - audit_started,
              "qualified": bool(measured["production_checks_passed"] and research.get("all_pairs_passed")
                                 and research.get("native_selection_equal"))}
    save_json(path, result)
    return result


def _calibrate_new(model, key, profile, group, method, chunk, common, folder, executor_type, *,
                   profile_qualified, initialization_record):
    """One cold pair, two warm pairs and measured complete validation reserve."""
    if any(record["stage"] != "DEV" for record in group["discovery"] + group["heldout"]):
        raise ValueError("Calibration is DEV-only.")
    import torch
    from experiments.pythia_compiler_study.cuda_reference import model_identity
    from experiments.pythia_compiler_study.reference import native_reference
    from experiments.pythia_compiler_study.budget import logit_comparison

    path = Path(folder) / (method + "_c" + str(chunk) + ".json")
    identity = {"profile": profile, "group": group, "method": method, "chunk": chunk,
                "common_key": common["record"]["canonical_full_key"], "source_sha256": digest(__file__)}
    previous = _existing(path, identity)
    if previous is not None:
        return previous
    if not profile_qualified:
        result = {"identity": identity, "method": method, "chunk": chunk, "qualified": False,
                  "completed": False, "error": "Exposed native profile did not qualify", "TEST_used": False}
        save_json(path, result)
        return result
    masks = common["arrays"]["masks20"][:2 * chunk]
    phases = {name: 0. for name in ("setup", "scoring", "selected_native_validation", "heldout_native_validation", "cleanup")}
    warm, contexts, checks, error, selected = [], [], [], None, None
    raw = {"masks": masks, "contrasts": np.full((2, len(masks)), np.nan), "targets": np.full(2, np.nan)}
    before = model_identity(model)
    torch.cuda.synchronize()
    memory = torch.cuda.memory_allocated()
    attempt_started = time.perf_counter()

    @contextmanager
    def phase(name):
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            phases[name] += time.perf_counter() - started

    try:
        with phase("setup"):
            for index, record in enumerate(group["discovery"]):
                owner = executor_type(model, record, method, masks[:chunk], chunk)
                contexts.append(owner)
                owner.prepare()
                if hasattr(owner.context.clean_logits, "detach"):
                    clean = owner.context.clean_logits.detach().cpu().numpy()
                else:
                    clean = np.asarray(owner.context.clean_logits)
                first, second = record["labels"]
                raw["targets"][index] = float(clean[0, first] - clean[0, second])
        for repetition in range(2):
            torch.cuda.synchronize()
            started = time.perf_counter()
            subset = masks[repetition * chunk:(repetition + 1) * chunk]
            for index, owner in enumerate(contexts):
                value = owner.evaluate(subset)
                raw["contrasts"][index, repetition * chunk:(repetition + 1) * chunk] = value["contrasts"]
                del value
            torch.cuda.synchronize()
            warm.append(time.perf_counter() - started)
        with phase("scoring"):
            losses, selected = rules.objective(raw["contrasts"], raw["targets"])
            raw.update(objective=losses, selected_mask=masks[selected])
        with phase("selected_native_validation"):
            for index, (record, owner) in enumerate(zip(group["discovery"], contexts)):
                value = owner.selected(masks[selected])
                native = native_reference(model, record, masks[selected:selected + 1], return_logits=True)
                checks.append(logit_comparison(np.asarray(value["logits"])[0], native["logits"][0].numpy(),
                                                record["labels"], native["contrasts"][0]))
                raw["selected_discovery_" + str(index)] = np.asarray(value["logits"])
                raw["native_discovery_" + str(index)] = native["logits"].numpy()
                del value, native
        with phase("heldout_native_validation"):
            for index, record in enumerate(group["heldout"]):
                heldout = executor_type(model, record, method, masks[selected:selected + 1], 1)
                try:
                    heldout.prepare()
                    value = heldout.selected(masks[selected])
                    native = native_reference(model, record, masks[selected:selected + 1], return_logits=True)
                    checks.append(logit_comparison(np.asarray(value["logits"])[0], native["logits"][0].numpy(),
                                                    record["labels"], native["contrasts"][0]))
                    raw["selected_heldout_" + str(index)] = np.asarray(value["logits"])
                    raw["native_heldout_" + str(index)] = native["logits"].numpy()
                    del value, native
                finally:
                    heldout.close()
                    heldout = None
    except BaseException as caught:
        error = {"type": type(caught).__name__, "message": str(caught), "interrupted": isinstance(caught, KeyboardInterrupt)}
    finally:
        with phase("cleanup"):
            for owner in reversed(contexts):
                owner.close()
            contexts.clear()
            owner = None
            gc.collect()
    state = model_identity(model) == before
    restored = torch.cuda.memory_allocated() <= memory + 16 * 1024**2
    backend_elapsed = time.perf_counter() - attempt_started
    arrays = path.with_suffix(".npz")
    _write_arrays(arrays, raw)
    result = {"identity": identity, "method": method, "chunk": chunk, "phases": phases,
              "cold_setup_seconds": phases["setup"], "warm_chunk_pair_seconds": warm,
              "validation_reserve_seconds": sum(value for name, value in phases.items() if name != "setup"),
              "measured_backend_attempt_seconds": backend_elapsed,
              "selected_checks": checks, "selected_index": selected, "error": error,
              "initialization_record": initialization_record,
              "completed": error is None, "state_restored": state, "temporary_restoration_passed": restored,
              "arrays": str(arrays.relative_to(ROOT)), "arrays_sha256": digest(arrays), "TEST_used": False}
    result["production_checks_passed"] = bool(error is None and len(warm) == 2 and len(checks) == 4
        and all(row["passed"] for row in checks) and state and restored)
    save_json(path.with_name(path.stem + ".production.json"), result)
    if not state or not restored:
        raise RuntimeError("Preserved DEV calibration failed restoration; reload before continuing.")
    if error and error.get("interrupted"):
        raise KeyboardInterrupt
    return result
