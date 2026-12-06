"""Independent original-model reference chunks, outside production clocks.

Reference caches never supply production scores or determine its selection.
Every committed native chunk is reused by complete input/profile/mask equality.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from analyses import pythia_induction_confirmation_contracts_v1 as rules
from analyses.pythia_induction_confirmation_cache_v1 import ExactCache, digest, save_json


ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "outputs/pythia_induction_compiler_confirmation_v1/native_reference_cache"


def chunk_key(profile, record, masks, full):
    masks = np.asarray(masks)
    if masks.ndim != 2 or masks.dtype != bool or not 0 < len(masks) <= 64:
        raise ValueError("Independent native chunks contain one to64 complete Boolean masks.")
    return rules.canonical({"schema": "induction_native_chunk_v1", "profile": profile,
        "literal_source_sha256": digest(ROOT / "experiments/pythia_compiler_study/reference.py"),
        "full_vectors": bool(full), "ordered_masks": [rules.reference_key(profile, record, row, masks.shape[1]) for row in masks]})


def references(model, key, profile, record, masks, *, full=False):
    """Return original full-model outputs; do not repeat terminal chunks."""
    call_started = time.perf_counter()
    masks = np.asarray(masks, dtype=bool)
    values, logits, links = [], [], []
    newly_measured, reused, new_count = 0., 0, 0
    cache = ExactCache(HOME / key)
    for start in range(0, len(masks), 64):
        subset = masks[start:start + 64]
        identity = chunk_key(profile, record, subset, full)
        saved = cache.get(identity)
        if saved is None:
            attempt = cache.path(identity).with_name(cache.path(identity).stem + ".attempt.json")
            if attempt.exists():
                raise RuntimeError("A failed/interrupted native audit is preserved; do not silently repeat model work.")
            save_json(attempt, {"canonical_full_key": identity, "status": "in_progress"})
            import torch
            from experiments.pythia_compiler_study.reference import native_reference
            from experiments.pythia_compiler_study.cuda_reference import model_identity

            before = model_identity(model)
            torch.cuda.synchronize()
            memory = torch.cuda.memory_allocated()
            started = time.perf_counter()
            try:
                value = native_reference(model, record, subset, return_logits=full)
                arrays = {"masks": subset, "contrasts": np.asarray(value["contrasts"], dtype=np.float64)}
                if full:
                    arrays["logits"] = value["logits"].numpy()
                del value
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                metadata = {"completed": True, "research_seconds": elapsed,
                            "state_restored": model_identity(model) == before,
                            "temporary_restoration_passed": torch.cuda.memory_allocated() <= memory + 16 * 1024**2,
                            "native_mask_forwards": len(subset), "native_capture_forwards": 2,
                            "production_scores_or_selection_used": False}
                report = cache.put(identity, arrays, metadata)
                save_json(attempt, {"canonical_full_key": identity, "status": "completed",
                                    "record_sha256": digest(cache.path(identity))})
                saved = report, arrays
                newly_measured += elapsed
                new_count += len(subset)
            except BaseException as error:
                save_json(attempt, {"canonical_full_key": identity, "status": "failed",
                    "research_seconds": time.perf_counter() - started,
                    "error": {"type": type(error).__name__, "message": str(error)}})
                raise
        else:
            reused += len(subset)
        report, arrays = saved
        metadata = report["metadata"]
        if not all(metadata.get(field) is True for field in ("completed", "state_restored", "temporary_restoration_passed")):
            raise RuntimeError("A preserved independent native chunk failed its state/resource contract.")
        if not np.array_equal(arrays["masks"], subset) or arrays["contrasts"].shape != (len(subset),):
            raise ValueError("A complete native reference changed exact ordered masks or output dimensions.")
        values.append(arrays["contrasts"])
        if full:
            logits.append(arrays["logits"])
        links.append({"path": str(cache.path(identity).relative_to(ROOT)), "sha256": digest(cache.path(identity)),
                      "start": start, "end": start + len(subset), "recorded_research_seconds": metadata["research_seconds"]})
    return {"contrasts": np.concatenate(values) if values else np.empty(0),
            "logits": np.concatenate(logits) if full and logits else None,
            "research_seconds_this_call": time.perf_counter() - call_started,
            "native_execution_seconds_this_call": newly_measured, "new_native_mask_forwards": new_count,
            "reused_native_mask_forwards": reused, "reference_chunks": links}


def paired_audit(model, key, profile, group, masks, actual, targets, selected):
    """All pairs are checked after selection; none are removed or reselected."""
    started = time.perf_counter()
    masks = np.asarray(masks, dtype=bool)
    if not len(masks):
        return {"completed_pairs": 0, "independently_qualified_pairs": 0,
                "native_selection_equal": selected is None, "research_seconds_this_call": 0.,
                "all_pairs_passed": True, "empty_prefix": True}, {"native_contrasts": np.empty((2, 0))}
    original = [references(model, key, profile, record, masks) for record in group["discovery"]]
    expected = np.asarray([row["contrasts"] for row in original])
    checks = rules.candidate_pair_qualification(actual, expected)
    losses, native_selected = rules.objective(expected, targets)
    result = {name: value for name, value in checks.items() if not isinstance(value, np.ndarray)}
    result.update(all_pairs_passed=bool(checks["passed"].all()), native_selected_index=native_selected,
                  native_selection_equal=selected is not None and int(selected) == native_selected,
                  research_seconds_this_call=time.perf_counter() - started,
                  native_execution_seconds_this_call=sum(row["native_execution_seconds_this_call"] for row in original),
                  reference_call_seconds_this_call=sum(row["research_seconds_this_call"] for row in original),
                  new_native_mask_forwards=sum(row["new_native_mask_forwards"] for row in original),
                  reused_native_mask_forwards=sum(row["reused_native_mask_forwards"] for row in original),
                  reference_chunks=[row["reference_chunks"] for row in original],
                  oracle_used_during_production=False)
    return result, {"native_contrasts": expected, "native_objective": losses,
                    **{"pair_" + name: value for name, value in checks.items() if isinstance(value, np.ndarray)}}
