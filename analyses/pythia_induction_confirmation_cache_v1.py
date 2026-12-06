"""Outcome-independent cache and phase-clock contracts for induction study.

Persistent native-reference records are research-audit evidence. Their cache
does not supply scores to production selection or waive timed selected-native
validation. Full-key equality, rather than digest equality, decides reuse.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from analyses import pythia_induction_confirmation_contracts_v1 as contracts


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, default=json_scalar) + "\n", encoding="utf-8")
    temporary.replace(path)


def json_scalar(value):
    """Publish NumPy metadata scalars as their exact ordinary JSON scalars."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError("Object of type " + type(value).__name__ + " is not JSON serializable")


class ExactCache:
    def __init__(self, directory):
        self.directory = Path(directory)

    def path(self, key):
        return self.directory / (contracts.key_digest(key) + ".json")

    def get(self, key):
        path = self.path(key)
        raw = path.with_suffix(".npz")
        report = json.loads(path.read_bytes()) if path.exists() else None
        if report is None and not raw.exists():
            return None
        if report is not None and report["canonical_full_key"] != key:
            raise ValueError("Cache digest collision or another complete source/input identity.")
        if report is not None and (report["arrays"] != raw.name or digest(raw) != report["arrays_sha256"]):
            raise ValueError("A completed immutable cache array changed.")
        with np.load(raw, allow_pickle=False) as saved:
            if str(saved["canonical_full_key"].item()) != key:
                raise ValueError("Committed raw cache data has another full identity.")
            metadata = json.loads(str(saved["metadata_json"].item()))
            arrays = {name: saved[name].copy() for name in saved.files if name not in ("canonical_full_key", "metadata_json")}
        if report is None:
            report = {"schema": "induction_exact_cache_record_v1", "canonical_full_key": key,
                      "arrays": raw.name, "arrays_sha256": digest(raw), "metadata": metadata,
                      "recovered_without_model_or_gradient_execution": True}
            save_json(path, report)
        elif report["metadata"] != metadata:
            raise ValueError("Published cache metadata differs from its committed raw evidence.")
        return report, arrays

    def put(self, key, arrays, metadata):
        if self.get(key) is not None:
            raise FileExistsError("Reuse completed common/reference work; never replace it.")
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = path.with_suffix(".npz")
        temporary = raw.with_suffix(".partial.npz")
        np.savez_compressed(temporary, **arrays, canonical_full_key=np.asarray(key),
                            metadata_json=np.asarray(contracts.canonical(metadata)))
        temporary.replace(raw)
        report = {"schema": "induction_exact_cache_record_v1", "canonical_full_key": key,
                  "arrays": raw.name, "arrays_sha256": digest(raw), "metadata": metadata}
        save_json(path, report)
        return report


def validate_common(report, arrays, nodes):
    if (report["metadata"].get("completed") is not True
            or report["metadata"].get("state_restored") is not True
            or report["metadata"].get("temporary_restoration_passed") is not True):
        raise ValueError("Preserved common work failed admission; never regenerate its completed gradient/proposals silently.")
    phases = report["metadata"]["phases"]
    expected = ("ranking", "proposal20_generation", "proposal50_generation")
    if set(phases) != set(expected) or any(not np.isfinite(phases[name]) or phases[name] < 0 for name in expected):
        raise ValueError("The authoritative common-preparation phase clocks are invalid.")
    cost = float(report["metadata"]["common_seconds"])
    if not np.isclose(cost, sum(phases.values()), rtol=1e-10, atol=1e-10):
        raise ValueError("SharedC differs from the measured ranking/proposal phases.")
    if arrays["scores"].shape != (nodes,) or not np.isfinite(arrays["scores"]).all():
        raise ValueError("Authoritative discovery scores are invalid.")
    for name, count, fraction in (("masks20", contracts.CAP, .20), ("masks50", 1024, .50)):
        masks = arrays[name]
        if (masks.dtype != bool or masks.shape != (count, nodes)
                or not np.all(masks.sum(axis=1) == max(1, round(nodes * fraction)))
                or len(np.unique(masks, axis=0)) != count):
            raise ValueError("The authoritative exact-cardinality proposal stream changed.")
    return cost


class BackendClock:
    """Actual backend wall time plus separately charged authoritative sharedC."""
    def __init__(self, common_seconds, synchronize, clock=time.perf_counter, initialization_seconds=0.):
        self.common = float(common_seconds)
        self.initialization = float(initialization_seconds)
        contracts.accounted_time(self.common, 0., self.initialization)
        self.synchronize, self.clock = synchronize, clock
        self.phases = {name: 0. for name in contracts.PHASES}
        self.synchronize()
        self.started = self.clock()

    @contextmanager
    def phase(self, name):
        if name not in self.phases:
            raise ValueError("Unknown measured backend phase.")
        self.synchronize()
        started = self.clock()
        try:
            yield
        finally:
            self.synchronize()
            self.phases[name] += self.clock() - started

    def remaining(self):
        return contracts.SECONDS - self.common - self.initialization - (self.clock() - self.started)

    def may_admit(self, chunk_prediction, validation_reserve, cleanup_reserve):
        values = tuple(map(float, (chunk_prediction, validation_reserve, cleanup_reserve)))
        if any(not np.isfinite(value) or value < 0 for value in values):
            raise ValueError("Admission reserves must be finite and nonnegative.")
        return not contracts.budget_room(self.common, self.initialization)["common_exhausted_budget"] and self.remaining() >= sum(values)

    def finish(self):
        self.synchronize()
        actual = self.clock() - self.started
        value = contracts.accounted_time(self.common, actual, self.initialization)
        value.update(backend_phases=dict(self.phases),
                     unassigned_backend_overhead_seconds=actual - sum(self.phases.values()),
                     budget_conforms=value["accounted_complete_seconds"] <= contracts.SECONDS,
                     backend_seconds_available=max(0., contracts.SECONDS - self.common - self.initialization))
        if value["unassigned_backend_overhead_seconds"] < -1e-8:
            raise ValueError("Nested or overlapping phase clocks exceed actual backend time.")
        return value
