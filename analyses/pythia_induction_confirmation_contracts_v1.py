"""CPU contracts for shared preparation, complete costs and pair qualification.

No model or Torch imports occur here. All ranking, bank-generation, native
reference and statistical functions remain the original frozen implementations.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from experiments.pythia_compiler_study.inputs import make_bank, seed_for, MODEL_GEOMETRY
from experiments.pythia_compiler_study.statistics import paired_interval, count_ratio_interval


MODELS = ("70m", "160m", "410m")
FRACTIONS = (.20, .50)
CHUNKS = (64, 256, 1024)
CONTROLS = ("native_graph_packed", "packed_graph_shared", "conditional_whole_core")
TREATMENT = "conditional_if"
METHODS = (*CONTROLS, TREATMENT)
CAP = 65536
SECONDS = 60.0
CONFIDENCE = .9833333333333333
PHASES = ("setup", "evaluation", "scoring", "selected_native_validation", "heldout_native_validation", "cleanup")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def group_records(records):
    if (len(records) != 32 or len({row["identity"] for row in records}) != 32
            or any(row.get("stage") != "TEST" or row.get("index") != index for index, row in enumerate(records))):
        raise ValueError("All32 distinct untouched TEST records must remain in original order.")
    return [{"group": group, "discovery": records[4 * group:4 * group + 2],
             "heldout": records[4 * group + 2:4 * group + 4],
             "original_TEST_indices": list(range(4 * group, 4 * group + 4))} for group in range(8)]


def dev_groups(records):
    if len(records) != 8 or any(row.get("stage") != "DEV" or row.get("index") != index for index, row in enumerate(records)):
        raise ValueError("Both original DEV workflow groups must be retained.")
    return [{"group": group, "discovery": records[4 * group:4 * group + 2],
             "heldout": records[4 * group + 2:4 * group + 4]} for group in range(2)]


def proposal_stream(scores, model, stage, group, fraction):
    geometry = MODEL_GEOMETRY[model]
    nodes = geometry["layers"] * (geometry["heads"] + 1)
    count = CAP if fraction == .20 else 1024
    return make_bank(nodes, fraction, count,
                     seed_for("induction_confirmation_v1", stage, model, group, fraction), scores)


def common_preparation_identity(model, stage, group, profile):
    return {"schema": "induction_shared_preparation_identity_v1", "model": model, "stage": stage,
            "native_and_source_profile": profile,
            "group": group["group"], "discovery": [{name: row[name] for name in ("identity", "input_ids", "donor_input_ids", "labels")}
                                                    for row in group["discovery"]],
            "ranking_steps": 5, "stream_counts": {"0.2": CAP, "0.5": 1024},
            "heldout_outcomes_used": False}


def objective(contrasts, targets):
    contrasts, targets = np.asarray(contrasts, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if contrasts.ndim != 2 or contrasts.shape[0] != 2 or targets.shape != (2,) or not contrasts.shape[1]:
        raise ValueError("Every candidate requires both discovery contexts.")
    if not np.isfinite(contrasts).all() or not np.isfinite(targets).all():
        raise ValueError("Incomplete/nonfinite candidate pairs cannot enter exact selection.")
    losses = np.mean((contrasts - targets[:, None]) ** 2, axis=0)
    return losses, int(np.argmin(losses))


def accounted_time(common_seconds, backend_seconds, initialization_seconds=0.):
    values = (float(initialization_seconds), float(common_seconds), float(backend_seconds))
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Shared and backend clocks must be finite and nonnegative.")
    return {"shared_initialization_seconds": values[0], "shared_preparation_seconds": values[1], "measured_backend_seconds": values[2],
            "accounted_complete_seconds": sum(values),
            "clock_kind": "Measured shared initializationI plus preparationC plus backend workflow; not uninterrupted wallclock"}


def budget_room(common_seconds, initialization_seconds=0.):
    if any(not math.isfinite(value) or value < 0 for value in (common_seconds, initialization_seconds)):
        raise ValueError("The authoritative shared cost must be finite and nonnegative.")
    return {"common_exhausted_budget": common_seconds + initialization_seconds >= SECONDS,
            "backend_seconds_available": max(0., SECONDS - common_seconds - initialization_seconds),
            "completed_pairs_if_common_exhausted": 0, "qualified_pairs_if_common_exhausted": 0}


def phase_rate_prediction(cell, common_seconds, initialization_seconds):
    """One prospective rule applied to every family/chunk before TEST."""
    if cell["method"] not in METHODS or cell["chunk"] not in CHUNKS:
        raise ValueError("A DEV cell is outside the common method/chunk grid.")
    if not cell.get("qualified"):
        return {**cell, "eligible": False, "predicted_pairs": None, "predicted_1024_seconds": None}
    setup, reserve = float(cell["cold_setup_seconds"]), float(cell["validation_reserve_seconds"])
    if any(not math.isfinite(value) or value < 0 for value in (setup, reserve)):
        raise ValueError("Cold setup and validation reserves must be finite and nonnegative.")
    pair_times = cell["warm_chunk_pair_seconds"]
    if len(pair_times) != 2 or any(not math.isfinite(value) or value <= 0 for value in pair_times):
        raise ValueError("Exactly two sequential complete warm chunk-pair times are required.")
    accounted_time(common_seconds, setup + reserve, initialization_seconds)
    mean_pair = float(np.mean(pair_times))
    remaining = max(0., SECONDS - common_seconds - initialization_seconds - setup - reserve)
    predicted = min(CAP, cell["chunk"] * math.floor(remaining / mean_pair))
    return {**cell, "eligible": True, "mean_warm_chunk_pair_seconds": mean_pair,
            "predicted_pairs": predicted,
            "predicted_1024_seconds": initialization_seconds + common_seconds + setup + (1024 // cell["chunk"]) * mean_pair + reserve,
            "prediction_scope": "DEV phase-rate prediction only; actual production clocks and independent audits determine outcomes"}


def select_dev_choices(cells, common_seconds, initialization_seconds):
    expected = {(method, chunk) for method in METHODS for chunk in CHUNKS}
    observed = [(cell["method"], cell["chunk"]) for cell in cells]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Every method/chunk cell, including failures, must be retained exactly once.")
    rows = [phase_rate_prediction(cell, common_seconds, initialization_seconds) for cell in cells]
    eligible = [row for row in rows if row["eligible"]]

    def order(row):
        return METHODS.index(row["method"]), CHUNKS.index(row["chunk"])

    def choose(methods, workload):
        pool = [row for row in eligible if row["method"] in methods]
        if not pool:
            return None
        if workload == "latency":
            best = min(pool, key=lambda row: (row["predicted_1024_seconds"], -row["validation_reserve_seconds"], *order(row)))
        else:
            best = min(pool, key=lambda row: (-row["predicted_pairs"], -row["validation_reserve_seconds"], *order(row)))
        return {"method": best["method"], "chunk": best["chunk"],
                "predicted_pairs": best["predicted_pairs"], "predicted_1024_seconds": best["predicted_1024_seconds"]}

    return {"latency": {"control": choose(CONTROLS, "latency"), "treatment": choose((TREATMENT,), "latency")},
            "capacity": {"control": choose(CONTROLS, "capacity"), "treatment": choose((TREATMENT,), "capacity")},
            "all_DEV_cells": rows, "common_preparation_seconds": common_seconds,
            "initialization_seconds": initialization_seconds, "TEST_outcomes_used": False}


def candidate_pair_qualification(actual, native, tolerance=1e-4):
    """Same absolute/scaled criteria, applied to each two-prompt candidate pair."""
    actual, native = np.asarray(actual, float), np.asarray(native, float)
    if actual.shape != native.shape or actual.ndim != 2 or actual.shape[0] != 2:
        raise ValueError("Independent audits must preserve every completed two-context pair.")
    finite = np.isfinite(actual).all(axis=0) & np.isfinite(native).all(axis=0)
    error = np.abs(actual - native)
    absolute = error.max(axis=0)
    infinity = absolute / np.maximum(1., np.abs(native).max(axis=0))
    l2 = np.linalg.norm(actual - native, axis=0) / np.maximum(1., np.linalg.norm(native, axis=0))
    passed = finite & (absolute <= tolerance) & (infinity <= tolerance) & (l2 <= tolerance)
    return {"passed": passed, "independently_qualified_pairs": int(passed.sum()),
            "completed_pairs": actual.shape[1], "absolute": absolute,
            "scaled_infinity": infinity, "scaled_l2": l2,
            "policy": "No pairs are removed from selection or counts retroactively; audit is outside production clock"}


def reference_key(profile, record, mask, nodes):
    mask = np.asarray(mask)
    if mask.shape != (nodes,) or mask.dtype != bool:
        raise ValueError("Canonical reference identity requires one complete Boolean node mask.")
    return canonical({"schema": "induction_original_native_reference_key_v1", "profile": profile,
                      "input_ids": record["input_ids"], "donor_input_ids": record["donor_input_ids"], "labels": record["labels"],
                      "nodes": nodes, "mask_bits_little_hex": np.packbits(mask, bitorder="little").tobytes().hex()})


def key_digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def timing_summary(baseline, treatment):
    if len(baseline) != 8 or len(treatment) != 8:
        raise ValueError("All eight paired groups are required; no successful subset interval.")
    return paired_interval(baseline, treatment, confidence=CONFIDENCE)


def capacity_summary(baseline, treatment):
    if len(baseline) != 8 or len(treatment) != 8:
        raise ValueError("All eight paired groups are required, including zeros/failures.")
    return count_ratio_interval(baseline, treatment, confidence=CONFIDENCE)
