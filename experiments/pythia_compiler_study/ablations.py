"""Exposed two-context diagnostics of routing, row pruning and exact sharing."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .execution import (OUT, ROOT, digest, errors, literal_bank, measured_cell,
                        read, save, save_arrays, source_manifest)
from .inputs import MODEL_GEOMETRY, make_bank, seed_for
from .ranking import rank_nodes


MODES = ("skip", "routing", "rows", "compiled", "cached_compiled", "shared",
         "canonical_cached", "canonical_shared")
FRACTION = 0.10
CANDIDATES = 1024
REPETITIONS = 2
BATCH = 1


def _identity(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _mode_qualification(summary, mode):
    comparisons = [comparison for case in summary["cases"] for comparison in case["comparisons"]
                   if comparison["mode"] == mode]
    restored = all(case["state_restored"] and case["temporary_restoration_passed"]
                   for case in summary["cases"])
    return bool(comparisons) and restored and all(row["passed"] for row in comparisons)


def _orders(key, task):
    offset = seed_for("ablation_order", key, task) % len(MODES)
    first = list(MODES[offset:] + MODES[:offset])
    return first, list(reversed(first))


def _verify_arrays(report, expected_path):
    arrays_path = (ROOT / report["arrays"]).resolve()
    if arrays_path != expected_path.resolve():
        raise ValueError("A saved ablation record points to a different raw array file.")
    if digest(arrays_path) != report["arrays_sha256"]:
        raise ValueError("Saved ablation observations changed after execution.")
    return arrays_path


def _terminal_cell(path, masks, reference, metadata, mode, mode_qualified):
    """Reuse a verified terminal outcome, including failed qualifications."""
    value = read(path)
    if any(value.get(key) != expected for key, expected in metadata.items()):
        raise ValueError("A saved ablation cell has different experiment metadata.")
    if value.get("mode") != mode:
        raise ValueError("A saved ablation cell has a different execution mode.")
    if not value.get("completed", False):
        if value.get("qualified", False) or value.get("batch") != BATCH:
            raise ValueError("A failed ablation cell has inconsistent qualification metadata.")
        return value
    if value.get("candidate_batch") != BATCH:
        raise ValueError("A saved ablation cell used a different candidate batch.")
    arrays_path = _verify_arrays(value, path.with_suffix(".npz"))
    with np.load(arrays_path, allow_pickle=False) as arrays:
        if not np.array_equal(arrays["masks"], masks):
            raise ValueError("A saved ablation cell has different candidate masks.")
        if not np.array_equal(arrays["reference"], reference):
            raise ValueError("A saved ablation cell has a different canonical reference.")
        comparison = errors(arrays["contrasts"], reference)
    request_qualified = bool(comparison["passed"] and value["temporary_restoration_passed"]
                             and value["state_restored"])
    if (comparison["passed"] != value["comparison"]["passed"]
            or request_qualified != value["request_qualified"]
            or mode_qualified != value["pretrained_mode_qualification_passed"]
            or value["qualified"] != (request_qualified and mode_qualified)):
        raise ValueError("Saved ablation qualification cannot be reconstructed.")
    if not np.isfinite(value["seconds"]) or value["seconds"] <= 0:
        raise ValueError("A completed ablation cell has an invalid request clock.")
    return value


def _ranking(model, key, task, group, folder, nodes):
    path = folder / "ranking.json"
    identity = _identity(group["discovery"])
    if path.exists():
        value = read(path)
        if value["discovery_identity"] != identity or value["steps"] != 5:
            raise ValueError("An exposed ablation ranking has different discovery inputs.")
        scores = np.asarray(value["scores"], dtype=np.float64)
    else:
        import torch

        torch.cuda.synchronize()
        started = time.perf_counter()
        scores = np.asarray(rank_nodes(model, group["discovery"], steps=5), dtype=np.float64)
        torch.cuda.synchronize()
        save(path, {"model": key, "task": task, "development_group": group["group"],
                    "discovery_identity": identity, "scores": scores.tolist(), "steps": 5,
                    "seconds": time.perf_counter() - started,
                    "method": "Five-step native discovery node-gradient proposals",
                    "discovery_only": True, "outside_bank_request_clocks": True})
    if scores.shape != (nodes,) or not np.isfinite(scores).all():
        raise ValueError("Ablation proposals require one finite discovery score per node.")
    return scores


def _summary(rows):
    complete = [row for row in rows if row.get("completed", False)]
    seconds = [row["seconds"] for row in complete]
    maxima = [row["comparison"]["absolute"] for row in complete
              if row["comparison"]["absolute"] is not None]
    return {
        "completed_repetitions": len(complete),
        "qualified_repetitions": sum(bool(row["qualified"]) for row in rows),
        "complete_repetition_pair": len(complete) == REPETITIONS,
        "all_repetitions_qualified": len(rows) == REPETITIONS and all(row["qualified"] for row in rows),
        "complete_request_seconds": seconds,
        "mean_completed_request_seconds": float(np.mean(seconds)) if seconds else None,
        "maximum_absolute_contrast_error": max(maxima) if maxima else None,
        "counters_by_repetition": [row.get("counters") for row in rows],
        "numerical_comparisons": [row.get("comparison") for row in rows],
        "pretrained_mode_qualification_passed": rows[0]["pretrained_mode_qualification_passed"],
    }


def run_ablations(model, key, inputs):
    """Complete or resume two exposed development-context diagnostics."""
    geometry = MODEL_GEOMETRY[key]
    nodes = geometry["layers"] * (geometry["heads"] + 1)
    qualification_path = OUT / key / "qualification/summary.json"
    qualification = read(qualification_path)
    mode_qualified = {mode: _mode_qualification(qualification, mode) for mode in MODES}
    source_identity = source_manifest()
    overall = {"schema": "pythia_development_ablations_v1", "model": key,
               "development_diagnostic": True, "exposed_contexts_per_model": 2,
               "timing_repetitions": REPETITIONS, "candidate_batch": BATCH,
               "candidates": CANDIDATES, "fraction": FRACTION,
               "population_intervals": None, "tasks": {},
               "interpretation": "Two exposed development contexts with repeated clocks; no population inference.",
               "control_comparisons": {
                   "routing_rows": "All modes use candidate batch one and the same native attention kernel.",
                   "additional_sharing": "cached_compiled and shared share the same first-block cache.",
                   "canonical_sharing": "canonical_cached and canonical_shared share the same first-block cache and full-token native geometry.",
                   "classic_compiled": "Classic compiled execution lacks the common first-block cache.",
                   "numerical_failures": "Unqualified schedules retain observations and support no qualified acceleration claim."}}
    for task in ("ioi", "colors"):
        group = inputs["tasks"][task]["development"][0]
        if len(group["discovery"]) != 2:
            raise ValueError("Ablation rankings require the two declared development discovery contexts.")
        record = group["discovery"][0]
        folder = OUT / key / "ablations" / task
        design = {"schema": "pythia_exposed_ablation_design_v1", "model": key, "task": task,
                  "development_group": group["group"], "discovery_record_index": 0,
                  "record_identity": _identity(record),
                  "discovery_identity": _identity(group["discovery"]),
                  "checkpoint_tokenizer": inputs["tokenizers"][key],
                  "sources": source_identity, "qualification_summary_sha256": digest(qualification_path),
                  "candidates": CANDIDATES, "fraction": FRACTION, "candidate_batch": BATCH,
                  "timing_repetitions": REPETITIONS, "modes": list(MODES),
                  "orders": list(_orders(key, task)), "population_intervals": None}
        design_path = folder / "design.json"
        if design_path.exists():
            if read(design_path) != design:
                raise ValueError("Ablation inputs, runtime sources or qualification records changed.")
        else:
            save(design_path, design)
        scores = _ranking(model, key, task, group, folder, nodes)
        bank_seed = seed_for(key, task, group["group"], FRACTION)
        masks = make_bank(nodes, FRACTION, CANDIDATES, bank_seed, scores)
        bank_path = folder / "bank.npz"
        if bank_path.exists():
            with np.load(bank_path, allow_pickle=False) as arrays:
                if not np.array_equal(arrays["masks"], masks) or not np.array_equal(arrays["scores"], scores):
                    raise ValueError("The exposed ablation proposal bank changed.")
        else:
            save_arrays(bank_path, masks=masks, scores=scores)
        canonical = folder / "canonical"
        if canonical.with_suffix(".json").exists():
            _verify_arrays(read(canonical.with_suffix(".json")), canonical.with_suffix(".npz"))
        reference, reference_record = literal_bank(model, record, masks, canonical)
        task_rows = {mode: [] for mode in MODES}
        for repetition, order in enumerate(_orders(key, task)):
            for mode in order:
                path = folder / ("rep_" + str(repetition) + "_" + mode + "_b1.json")
                metadata = {"model": key, "task": task, "stage": "development_ablation",
                            "development_group": group["group"], "discovery_record_index": 0,
                            "record_identity": _identity(record), "repetition": repetition,
                            "execution_order": order, "fraction": FRACTION, "candidates": CANDIDATES,
                            "development_diagnostic": True, "exposed_contexts_per_model": 2,
                            "population_intervals": None, "design_sha256": digest(design_path),
                            "canonical_arrays_sha256": reference_record["arrays_sha256"]}
                if path.exists():
                    value = _terminal_cell(path, masks, reference, metadata, mode, mode_qualified[mode])
                else:
                    value = measured_cell(model, record, masks, mode, BATCH, reference, path, metadata)
                    value["request_qualified"] = bool(value["qualified"])
                    value["pretrained_mode_qualification_passed"] = mode_qualified[mode]
                    value["qualified"] = value["request_qualified"] and mode_qualified[mode]
                    save(path, value)
                task_rows[mode].append(value)
                print("ablation", key, task, repetition, mode, value.get("seconds"), value["qualified"], flush=True)
        task_result = {"development_group": group["group"], "discovery_record_index": 0,
                       "exposed_contexts": 1, "bank_seed": bank_seed,
                       "bank_sha256": digest(bank_path), "canonical_reference": reference_record,
                       "modes": {mode: _summary(task_rows[mode]) for mode in MODES}}
        save(folder / "summary.json", task_result)
        overall["tasks"][task] = task_result
    save(OUT / key / "ablations/summary.json", overall)
    return overall
