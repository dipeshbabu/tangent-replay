"""Reconstruct the saved local Pythia study without loading a neural model."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.pythia_compiler_study.inputs import BANK_SIZES, FRACTIONS, MODEL_GEOMETRY, make_bank, seed_for


ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("artifacts/pythia_compiler_study_v1/local_study_v1")
OUTPUTS = Path("outputs/pythia_compiler_study_v1")
MODES = ("dense", "prefix", "skip", "grouped", "serial", "routing", "rows", "compiled", "cached_compiled", "shared")
MODE_ALIASES = {"cached_compiled": "compiled_first_block_cache", "shared": "structural_shared"}
EXTENSION_MODES = ("packed_cached", "packed_shared", "packed_unpacked", "packed_readout", "packed_mlp",
                   "packed_graph_cached", "packed_graph_shared", "packed_graph_unpacked", "packed_graph_readout", "packed_graph_mlp",
                   "native_graph", "native_graph_packed", "canonical_cached_transport", "canonical_shared_transport")
PACKED_PROFILE_CONFIGS = {"packed_cached": ("packed", False), "packed_shared": ("packed", True),
                          "packed_unpacked": ("unpacked", True), "packed_readout": ("readout_only", True),
                          "packed_mlp": ("mlp_only", True)}
PACKED_PROFILE_CONFIGS.update({"packed_graph_" + name.removeprefix("packed_"): value
                               for name, value in tuple(PACKED_PROFILE_CONFIGS.items())})
TOLERANCE = 1e-4
RESTORATION_ALLOWANCE = 16 * 1024 ** 2


def qualification_vectors(actual, reference, logits, reference_logits):
    """Reconstruct the original contract and report original FP32 bits separately."""
    contrast = compare_vectors(actual, reference)
    logits, reference_logits = np.asarray(logits), np.asarray(reference_logits)
    valid = (logits.shape == reference_logits.shape and logits.ndim == 2 and bool(logits.size)
             and np.isfinite(logits).all() and np.isfinite(reference_logits).all())
    infinity = norm = None
    argmax = exact = False
    if valid:
        delta = logits.astype(float) - reference_logits.astype(float)
        infinity = float(np.max(np.abs(delta))) / max(1.0, float(np.max(np.abs(reference_logits))))
        norm = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(reference_logits.astype(float))))
        argmax = bool(np.array_equal(logits.argmax(1), reference_logits.argmax(1)))
        exact = (logits.dtype == reference_logits.dtype == np.float32
                 and bool(np.array_equal(np.ascontiguousarray(logits).view(np.uint32),
                                         np.ascontiguousarray(reference_logits).view(np.uint32))))
    return {**contrast, "full_scaled_infinity": infinity, "full_scaled_l2": norm,
            "argmax_equal": argmax, "exact_fp32": exact,
            "contract_passed": bool(contrast["passed"] and valid and infinity <= TOLERANCE
                                    and norm <= TOLERANCE and argmax)}


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_vectors(actual, reference):
    actual, reference = np.asarray(actual, float), np.asarray(reference, float)
    if actual.shape != reference.shape or not actual.size:
        return {"finite": False, "absolute": None, "scaled_infinity": None, "scaled_l2": None, "passed": False}
    finite = bool(np.isfinite(actual).all() and np.isfinite(reference).all())
    if not finite:
        return {"finite": False, "absolute": None, "scaled_infinity": None, "scaled_l2": None, "passed": False}
    difference = actual - reference
    absolute = float(np.max(np.abs(difference)))
    infinity = absolute / max(1.0, float(np.max(np.abs(reference))))
    norm = float(np.linalg.norm(difference)) / max(1.0, float(np.linalg.norm(reference)))
    return {"finite": True, "absolute": absolute, "scaled_infinity": infinity, "scaled_l2": norm,
            "passed": absolute <= TOLERANCE and infinity <= TOLERANCE and norm <= TOLERANCE}


def heldout_metrics(selected_logits, full_logits, records):
    selected, full = np.asarray(selected_logits), np.asarray(full_logits)
    if selected.ndim != 2 or selected.shape != full.shape or len(selected) != len(records):
        raise ValueError("Held-out readouts must contain every vocabulary row for every held-out prompt.")
    if not np.isfinite(selected).all() or not np.isfinite(full).all():
        raise ValueError("Held-out readouts contain nonfinite values.")
    correctness, contrasts, targets = [], [], []
    for index, record in enumerate(records):
        first, second = record["labels"]
        contrasts.append(float(selected[index, first] - selected[index, second]))
        targets.append(float(full[index, first] - full[index, second]))
        selected_argmax, full_argmax = int(selected[index].argmax()), int(full[index].argmax())
        correctness.append({"selected": selected_argmax == first, "full": full_argmax == first,
                            "selected_argmax": selected_argmax, "full_argmax": full_argmax, "target": first})
    contrasts, targets = np.asarray(contrasts), np.asarray(targets)
    return {"correctness": correctness, "contrasts": contrasts, "targets": targets,
            "selected_correct": sum(row["selected"] for row in correctness),
            "full_correct": sum(row["full"] for row in correctness), "prompts": len(records),
            "contrast_mse": float(np.mean((contrasts - targets) ** 2))}


def budget_logit_comparison(actual, reference, labels):
    actual, reference = np.asarray(actual), np.asarray(reference)
    finite = actual.shape == reference.shape and actual.ndim == 1 and np.isfinite(actual).all() and np.isfinite(reference).all()
    if not finite:
        return {"finite": False, "absolute": None, "scaled_infinity": None, "scaled_l2": None,
                "contrast_absolute": None, "argmax_equal": False, "passed": False}
    difference = actual.astype(float) - reference.astype(float)
    absolute = float(np.max(np.abs(difference)))
    infinity = absolute / max(1.0, float(np.max(np.abs(reference))))
    norm = float(np.linalg.norm(difference)) / max(1.0, float(np.linalg.norm(reference.astype(float))))
    first, second = labels
    contrast = abs(float(actual[first] - actual[second]) - float(reference[first] - reference[second]))
    argmax = int(actual.argmax()) == int(reference.argmax())
    return {"finite": True, "absolute": absolute, "scaled_infinity": infinity, "scaled_l2": norm,
            "contrast_absolute": contrast, "argmax_equal": argmax,
            "passed": contrast <= TOLERANCE and infinity <= TOLERANCE and norm <= TOLERANCE and argmax}


def replay_adaptive(values, targets, arrays, chunk=64):
    """Independently replay nonnegative-loss rejection from saved observations."""
    values, targets = np.asarray(values, float), np.asarray(targets, float)
    prompts, candidates = values.shape
    observed = np.isfinite(values)
    if targets.shape != (prompts,) or not np.isfinite(targets).all() or np.isinf(values).any():
        raise ValueError("Adaptive observations have invalid target or missing-value representations.")
    partial = np.zeros(candidates)
    counts = np.zeros(candidates, dtype=np.int64)
    rejected = np.zeros(candidates, dtype=bool)
    incumbents = np.full(candidates, np.nan)

    def consume(prompt, indices):
        if not np.all(observed[prompt, indices]):
            raise ValueError("An adaptive step lacks an observation required by the rejection trace.")
        partial[indices] += (values[prompt, indices] - targets[prompt]) ** 2
        counts[indices] += 1

    for prompt in range(prompts):
        consume(prompt, np.asarray([0]))
    incumbent, loss = 0, partial[0]
    for start in range(1, candidates, chunk):
        active = np.arange(start, min(start + chunk, candidates))
        for prompt in range(prompts):
            if not len(active):
                break
            consume(prompt, active)
            if prompt == prompts - 1:
                for index in active:
                    if partial[index] < loss or (partial[index] == loss and index < incumbent):
                        incumbent, loss = int(index), partial[index]
            else:
                eliminated = active[partial[active] > loss]
                rejected[eliminated] = True
                incumbents[eliminated] = loss
                active = active[partial[active] <= loss]
    full = counts == prompts
    expected_observed = np.arange(prompts)[:, None] < counts[None, :]
    checks = (np.array_equal(observed, expected_observed)
              and np.array_equal(arrays["adaptive_completed_prompt_counts"], counts)
              and np.array_equal(arrays["adaptive_partial_losses"], partial)
              and np.array_equal(arrays["adaptive_rejected_flags"], rejected)
              and np.array_equal(arrays["adaptive_rejection_incumbents"], incumbents, equal_nan=True)
              and np.all(full | rejected) and np.all(partial[rejected] > incumbents[rejected]))
    objective = np.full(candidates, np.nan)
    objective[full] = partial[full] / prompts
    return {"passed": bool(checks), "objective": objective, "selected_index": incumbent,
            "candidate_prompt_evaluations": int(counts.sum()), "candidates_decided": candidates,
            "fully_scored_candidates": int(full.sum()), "rejected_candidates": int(rejected.sum())}


class SavedStudyAudit:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.failures = []
        self.missing = set()
        self.inventory = {}
        self.array_digests_checked = set()
        self.relocated_arrays = []
        self.preserved_sources = {}
        self.preserved_source_uses = []
        self.checked_source_manifests = set()

    def path(self, value):
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("A saved evidence path escaped the study root.")
        return path

    def label(self, path):
        return str(Path(path).relative_to(self.root))

    def require(self, condition, path, message):
        if not condition:
            self.failures.append({"path": self.label(path), "message": message})
        return bool(condition)

    def read(self, path, required=True):
        path = Path(path)
        if not path.is_file():
            if required:
                self.missing.add(self.label(path))
            return None
        try:
            return json.loads(path.read_bytes())
        except (OSError, ValueError) as error:
            self.failures.append({"path": self.label(path), "message": "Unreadable JSON: " + str(error)})
            return None

    def arrays(self, record, report_path):
        if record is None:
            return None
        if "arrays" not in record or "arrays_sha256" not in record:
            self.require(False, report_path, "A completed observation lacks its raw-array digest.")
            return None
        path = self.array_path(record, report_path)
        if not path.is_file():
            self.missing.add(self.label(path))
            return None
        actual = file_digest(path)
        self.inventory[self.label(path)] = actual
        if not self.require(actual == record["arrays_sha256"], path, "Raw-array digest differs from its saved report."):
            return None
        self.array_digests_checked.add(self.label(path))
        try:
            with np.load(path, allow_pickle=False) as arrays:
                return {name: arrays[name].copy() for name in arrays.files}
        except (OSError, ValueError) as error:
            self.require(False, path, "Unreadable raw arrays: " + str(error))
            return None

    def array_path(self, record, report_path):
        declared = self.path(record["arrays"])
        report_path = Path(report_path)
        if "development_trials" in report_path.parts:
            name = Path(str(record["arrays"]).replace("\\", "/")).name
            relocated = report_path.parent / name
            if relocated.is_file() and file_digest(relocated) == record["arrays_sha256"]:
                entry = {"declared": self.label(declared), "preserved": self.label(relocated),
                         "sha256": record["arrays_sha256"]}
                if entry not in self.relocated_arrays:
                    self.relocated_arrays.append(entry)
                return relocated
        return declared

    def compare_report(self, saved, derived, path):
        for key in ("finite", "absolute", "scaled_infinity", "scaled_l2", "passed"):
            actual, expected = saved.get(key), derived.get(key)
            if isinstance(expected, bool) or expected is None:
                self.require(actual == expected, path, "Saved comparison field differs from raw arrays: " + key)
            else:
                valid = isinstance(actual, (int, float)) and np.isfinite(actual)
                self.require(valid and np.isclose(actual, expected, rtol=1e-9, atol=1e-12), path,
                             "Saved comparison field differs from raw arrays: " + key)

    def metadata(self, record, path, expected):
        for key, value in expected.items():
            self.require(record.get(key) == value, path, "Saved metadata differs from its expected cell: " + key)

    def provenance(self, models):
        home = self.path(STUDY)
        inputs = self.read(home / "inputs.json")
        registration = self.read(home / "registration_v1.json")
        registration_path = home / "registration_v1.json"
        if inputs is None or registration is None:
            return inputs, registration, None, False
        self.load_preserved_source_manifests(registration, registration_path)
        self.require(registration.get("inputs_sha256") == file_digest(home / "inputs.json"),
                     registration_path, "Registered input identity changed.")
        design_path = home / "protocol_input_freeze_v1.json"
        design = self.read(design_path)
        expected_design = deepcopy(design)
        if "sharing_extension" in registration:
            extension_path = home / "shared_extension_protocol_v1.json"
            extension = self.read(extension_path)
            self.require(extension is not None and registration["sharing_extension"] == extension
                         and registration.get("sharing_extension_sha256") == file_digest(extension_path),
                         registration_path, "The registered prospective sharing extension changed.")
            if expected_design is not None and extension is not None:
                expected_design["fixed_budget"]["methods"] = extension["fixed_budget"]["methods"]
        if "adaptive_extension" in registration:
            path = home / "adaptive_extension_protocol_v1.json"
            extension = self.read(path)
            self.require(extension is not None and registration["adaptive_extension"] == extension
                         and registration.get("adaptive_extension_sha256") == file_digest(path), registration_path,
                         "The registered prospective adaptive extension changed.")
        if "native_geometry_amendment" in registration:
            path = home / "native_geometry_amendment_v1.json"
            amendment = self.read(path)
            self.require(amendment is not None and registration["native_geometry_amendment"] == amendment
                         and registration.get("native_geometry_amendment_sha256") == file_digest(path), registration_path,
                         "The registered native-geometry amendment changed.")
        self.require(registration.get("design") == expected_design, registration_path,
                     "Registered design differs from the input freeze and its explicit prospective extension.")
        if design:
            self.require(design.get("inputs_sha256") == file_digest(home / "inputs.json"), design_path,
                         "Input-freeze digest differs from the saved cohort.")
        for name, expected in registration.get("sources", {}).items():
            path = self.path(name)
            self.require(path.is_file() and file_digest(path) == expected, path, "Registered runtime source changed or is missing.")
        self.require(bool(registration.get("sources")), registration_path, "The runtime source registration is empty.")
        for name, expected in inputs.get("source_files", {}).items():
            path = self.path(name)
            self.require(path.is_file() and file_digest(path) == expected, path, "Public source-data identity changed.")
        for key, record in inputs.get("tokenizers", {}).items():
            path = self.path(record["path"])
            self.require(path.is_file() and file_digest(path) == record["sha256"], path, "Frozen tokenizer identity changed.")
        suite = {row["repository"].split("pythia-")[1]: row
                 for row in registration.get("checkpoint_suite", {}).get("models", [])}
        checkpoint_checks = {}
        for key in models:
            receipt_path = self.path("artifacts/pythia_compiler_study_v1/" + key + "_checkpoint_cache_v1.json")
            receipt = self.read(receipt_path)
            valid = receipt is not None and key in suite
            if valid:
                valid = (receipt.get("repository") == suite[key]["repository"]
                         and receipt.get("revision") == suite[key]["immutable_revision"]
                         and receipt.get("official_weight_etag_matches_sha256") is True)
                self.require(valid, receipt_path, "Checkpoint acquisition identity differs from the registration.")
                for record in receipt.get("files", []):
                    path = self.path(str(Path(receipt["local_directory"]) / record["file"]))
                    matches = path.is_file() and path.stat().st_size == record["bytes"] and file_digest(path) == record["sha256"]
                    self.require(matches, path, "Checkpoint cache file identity differs from the acquisition receipt.")
                    valid = valid and matches
            checkpoint_checks[key] = bool(valid)
        return inputs, registration, file_digest(registration_path), all(checkpoint_checks.values())

    def inventory_outputs(self):
        partial = []
        paths = [path for folder in (self.path(OUTPUTS), self.path(STUDY)) if folder.exists()
                 for path in folder.rglob("*")]
        for path in sorted(paths):
            if not path.is_file():
                continue
            if ".partial" in path.name:
                partial.append(self.label(path))
                continue
            if path.suffix not in (".json", ".npz"):
                continue
            if path.suffix == ".json":
                record = self.read(path)
                if isinstance(record, dict) and record.get("schema") in (
                        "pythia_local_saved_audit_v1", "pythia_local_study_summary_v1"):
                    continue
                if record is not None:
                    self._array_links(record, path)
            self.inventory[self.label(path)] = file_digest(path)
        return partial

    def _array_links(self, value, report_path):
        if isinstance(value, dict):
            if "arrays" in value and "arrays_sha256" in value:
                path = self.array_path(value, report_path)
                if not path.is_file():
                    self.missing.add(self.label(path))
                else:
                    actual = file_digest(path)
                    self.inventory[self.label(path)] = actual
                    self.require(actual == value["arrays_sha256"], path, "A declared raw-array digest changed.")
                    self.array_digests_checked.add(self.label(path))
            for nested in value.values():
                self._array_links(nested, report_path)
        elif isinstance(value, list):
            for nested in value:
                self._array_links(nested, report_path)

    def bound_record(self, identity, parent_path):
        """Read an immutable evidence link only after checking its JSON digest."""
        if not self.require(isinstance(identity, dict) and isinstance(identity.get("path"), str)
                            and isinstance(identity.get("sha256"), str), parent_path,
                            "An evidence receipt lacks its path and digest."):
            return None, None
        path = self.path(identity["path"])
        record = self.read(path)
        if record is None:
            return path, None
        self.inventory[self.label(path)] = file_digest(path)
        if not self.require(file_digest(path) == identity["sha256"], path, "A registered evidence receipt changed."):
            return path, None
        return path, record

    def evidence_sources(self, sources, path):
        valid = self.require(isinstance(sources, dict) and bool(sources), path,
                             "Qualification evidence has no bound execution sources.")
        if isinstance(sources, dict):
            for name, expected in sources.items():
                source = self.path(name)
                matches = source.is_file() and file_digest(source) == expected
                preserved = self.preserved_sources.get((str(Path(name)), expected))
                if not matches and preserved is not None:
                    snapshot = self.path(preserved)
                    matches = snapshot.is_file() and file_digest(snapshot) == expected
                    if matches:
                        entry = {"source": name, "sha256": expected, "preserved": preserved}
                        if entry not in self.preserved_source_uses:
                            self.preserved_source_uses.append(entry)
                valid = self.require(matches, source,
                                     "A qualification execution source or input changed.") and valid
        return valid

    def load_preserved_source_manifests(self, registration, parent_path):
        """Verify explicitly registered old source versions without rewriting receipts."""
        links = registration.get("preserved_source_manifests", [])
        self.require(isinstance(links, list), parent_path, "Preserved source manifests must be a list of immutable links.")
        if not isinstance(links, list):
            return
        for link in links:
            identity = (link.get("path"), link.get("sha256")) if isinstance(link, dict) else (None, None)
            if identity in self.checked_source_manifests:
                continue
            path, manifest = self.bound_record(link, parent_path)
            if manifest is None:
                continue
            valid = self.require(manifest.get("schema") == "pythia_preserved_execution_sources_v1", path,
                                 "A preserved source manifest has an unknown schema.")
            for name, record in manifest.get("sources", {}).items():
                expected = record.get("sha256")
                snapshot = self.path(record["snapshot"])
                matches = (snapshot.is_file() and record.get("snapshot_sha256") == expected
                           and file_digest(snapshot) == expected)
                valid_entry = self.require(matches, snapshot, "A preserved execution source snapshot changed.")
                if valid and valid_entry:
                    self.preserved_sources[(str(Path(name)), expected)] = self.label(snapshot)
                    self.inventory[self.label(snapshot)] = expected
            for name, expected in manifest.get("original_protocol_receipts", {}).items():
                receipt = self.path(name)
                self.require(receipt.is_file() and file_digest(receipt) == expected, receipt,
                             "An original allocation bound by the preserved source version changed.")
            self.checked_source_manifests.add(identity)

    def restored_observation(self, record, path):
        before, after = record.get("before_allocated_bytes"), record.get("after_allocated_bytes")
        measured = (isinstance(before, (int, float)) and isinstance(after, (int, float))
                    and np.isfinite(before) and np.isfinite(after) and before >= 0 and after >= 0)
        restored = bool(measured and after <= before + RESTORATION_ALLOWANCE)
        self.require(record.get("temporary_restoration_passed") == restored, path,
                     "Qualification restoration differs from the measured allocation delta.")
        return restored and record.get("state_restored") is True

    def original_qualification(self, key, task, group):
        path = self.path(OUTPUTS / key / "qualification" / f"{task}_{group}.json")
        record = self.read(path)
        if record is None:
            return None
        arrays_path = self.array_path(record, path)
        if not arrays_path.is_file():
            self.missing.add(self.label(arrays_path))
            return None
        if not self.require(file_digest(arrays_path) == record.get("arrays_sha256"), arrays_path,
                            "Original qualification reference arrays changed."):
            return None
        self.array_digests_checked.add(self.label(arrays_path))
        with np.load(arrays_path, allow_pickle=False) as arrays:
            return {name: arrays[name].copy() for name in ("masks", "reference_logits", "reference_contrasts")}

    def extension_qualification(self, key, choice, registration=None):
        """Admit exact selected configurations from linked original-reference evidence."""
        result = {"receipts": {}, "roles": {}, "cases": {}}
        if not choice:
            return result
        self.load_preserved_source_manifests(registration or {}, self.path(STUDY / "registration_v1.json"))
        definitions = (registration or {}).get("qualification_receipts", {}).get(key, {})
        inputs_path = self.path(STUDY / "inputs.json")
        inputs = self.read(inputs_path)
        if inputs is None:
            return result
        contexts = {(task, group): inputs["tasks"][task]["development"][group]["discovery"][0]
                    for task in ("ioi", "colors") for group in (0, 1)}
        expected_original = {}
        for role in ("native", "compiled", "shared"):
            config = choice.get(role, {})
            mode = config.get("mode")
            if mode not in EXTENSION_MODES:
                continue
            receipt_id = config.get("qualification_receipt")
            role_result = {"mode": mode, "batch": config.get("batch"), "receipt": receipt_id,
                           "cases": [], "contract_passed": False, "all_exact_fp32": False}
            result["roles"][role] = role_result
            parent_path = self.path(OUTPUTS / key / "development/choice.json")
            if not self.require(isinstance(receipt_id, str) and receipt_id in definitions, parent_path,
                                "A selected extension configuration lacks its registered qualification receipt."):
                continue
            path, summary = self.bound_record(definitions[receipt_id], parent_path)
            if summary is None:
                continue
            before_failures = len(self.failures)
            self.require(summary.get("model") == key, path, "A qualification receipt names another model.")
            kind = summary.get("schema")
            packed_kind = kind in ("pythia_packed_qualification_v1", "pythia_graph_packed_qualification_v1")
            if packed_kind:
                rows = summary.get("cells", [])
                protocol_rows = {row.get("protocol_receipt") for row in rows if row.get("protocol_receipt")}
                self.require(bool(protocol_rows), path, "Packed qualification has no prospectively bound source receipt.")
                for protocol_name in protocol_rows:
                    linked = [row for row in rows if row.get("protocol_receipt") == protocol_name]
                    checksums = {row.get("protocol_receipt_sha256") for row in linked}
                    self.require(len(checksums) == 1 and summary.get("protocol_receipt_sha256") in checksums,
                                 path, "Packed qualification cells disagree on their prospective allocation.")
                    protocol_path, protocol = self.bound_record({"path": protocol_name,
                                                                "sha256": linked[0].get("protocol_receipt_sha256")}, path)
                    if protocol:
                        self.evidence_sources(protocol.get("sources_and_inputs"), protocol_path)
                        if mode.startswith("packed_graph_"):
                            self.require("graph" in protocol.get("operator_backends", [])
                                         and any(Path(name).name == "pythia_graph_operators_v1.py"
                                                 for name in protocol.get("sources_and_inputs", {})), protocol_path,
                                         "Graph-packed qualification lacks its declared engine source or backend allocation.")
                profile, sharing = PACKED_PROFILE_CONFIGS.get(mode, (mode, mode == "canonical_shared_transport"))
                selected_rows = [row for row in rows if row.get("profile") == profile
                                 and row.get("sharing") is sharing and row.get("slab") == config.get("batch")
                                 and (row.get("operator_backend") == "graph" and row.get("operator_engine_enabled") is True
                                      if mode.startswith("packed_graph_") else row.get("operator_backend") in (None, "eager", "eager_native")
                                      and row.get("operator_engine_enabled") is not True)]
            elif kind == "pythia_native_graph_qualification_summary_v1":
                rows = summary.get("cases", [])
                identities = summary.get("identities", {})
                self.evidence_sources(identities.get("sources"), path)
                self.require(identities.get("inputs_sha256") == file_digest(inputs_path), path,
                             "Graph qualification used different frozen prompts.")
                checkpoint_path = self.path("artifacts/pythia_compiler_study_v1/" + key + "_checkpoint_cache_v1.json")
                checkpoint = self.read(checkpoint_path)
                if checkpoint:
                    weight = next((row for row in checkpoint.get("files", []) if row.get("file") == "model.safetensors"), {})
                    self.require(identities.get("repository") == checkpoint.get("repository")
                                 and identities.get("revision") == checkpoint.get("revision")
                                 and identities.get("checkpoint_sha256") == weight.get("sha256"), path,
                                 "Graph qualification checkpoint differs from the pinned official cache receipt.")
                packed_graph = identities.get("pack_readout", False)
                profile = summary.get("mode", summary.get("profile", "native_graph_packed" if packed_graph is True else "native_graph"))
                selected_rows = rows if profile == mode and config.get("batch") == 1 else []
            else:
                self.require(False, path, "Unknown extension qualification receipt schema.")
                selected_rows = []
            self.require(len(selected_rows) == 4, path,
                         "The selected extension configuration does not contain exactly four qualification contexts.")
            for task, group in contexts:
                prompt = contexts[(task, group)]
                matching = [row for row in selected_rows
                            if (row.get("context_identity") == prompt["identity"] if packed_kind
                                else row.get("task") == task and row.get("group") == group)]
                item = {"task": task, "group": group, "contract_passed": False, "exact_fp32": False}
                role_result["cases"].append(item)
                if not self.require(len(matching) == 1, path, "A selected qualification context is absent or duplicated."):
                    continue
                row = matching[0]
                arrays = self.arrays(row, path)
                if arrays is None:
                    continue
                if (task, group) not in expected_original:
                    expected_original[(task, group)] = self.original_qualification(key, task, group)
                original = expected_original[(task, group)]
                if original is None:
                    continue
                same_reference = all(np.array_equal(arrays.get(name), original[name])
                                     for name in ("masks", "reference_logits", "reference_contrasts"))
                self.require(same_reference, path,
                             "Extension qualification changed original masks or singleton-native references.")
                source = row.get("reference_identity") if packed_kind else row.get("identities", {}).get("original_eager_reference")
                if isinstance(source, dict):
                    for name in ("record", "arrays"):
                        linked = self.path(source[name])
                        self.require(linked.is_file() and file_digest(linked) == source[name + "_sha256"], linked,
                                     "An extension's original-reference provenance changed.")
                else:
                    self.require(False, path, "An extension qualification lacks original-reference provenance.")
                if packed_kind:
                    self.require(row.get("input_identity") == {name: prompt[name] for name in ("input_ids", "donor_input_ids", "labels")},
                                 path, "Packed qualification input identities differ from their frozen context.")
                    actual, logits = arrays.get("contrasts"), arrays.get("logits")
                else:
                    self.require(all(np.array_equal(arrays.get(name), prompt[name]) for name in ("input_ids", "donor_input_ids", "labels")),
                                 path, "Graph qualification input identities differ from their frozen context.")
                    self.require(row.get("pack_readout", False) is (mode == "native_graph_packed")
                                 and row.get("independent_reference", mode == "native_graph") is (mode == "native_graph"), path,
                                 "Graph qualification conflates the full native reference and packed-readout control.")
                    actual, logits = arrays.get("graph_contrasts"), arrays.get("graph_logits")
                if actual is None or logits is None:
                    self.require(False, path, "Qualification omitted its executed contrast or full-vocabulary observations.")
                    continue
                derived = qualification_vectors(actual, original["reference_contrasts"], logits, original["reference_logits"])
                restored = self.restored_observation(row, path)
                if logits.shape == original["reference_logits"].shape:
                    first, second = prompt["labels"]
                    self.require(np.array_equal(actual, (logits[:, first] - logits[:, second]).astype(float)), path,
                                 "Qualification contrasts differ from its own raw FP32 full-vocabulary scores.")
                if packed_kind:
                    saved = row.get("comparison", {})
                    self.require(saved.get("numerical_contract_passed") == derived["contract_passed"], path,
                                 "Packed qualification's numerical contract disagrees with raw observations.")
                    self.require(saved.get("exact_bits", {}).get("exact_fp32") == derived["exact_fp32"], path,
                                 "Packed qualification's exact-bit diagnostic disagrees with raw observations.")
                    self.require(row.get("qualified") == (derived["contract_passed"] and restored), path,
                                 "Packed qualification's admission flag disagrees with reconstructed checks.")
                else:
                    self.require(row.get("full_vocabulary_comparison", {}).get("fp32_bitwise_equal") == derived["exact_fp32"],
                                 path, "Graph qualification's exact-bit diagnostic disagrees with raw observations.")
                    actual32, expected32 = np.asarray(actual, np.float32), np.asarray(original["reference_contrasts"], np.float32)
                    contrast_exact = (np.array_equal(actual, actual32.astype(float))
                                      and np.array_equal(original["reference_contrasts"], expected32.astype(float))
                                      and np.array_equal(actual32.view(np.uint32), expected32.view(np.uint32)))
                    self.require(row.get("contrast_comparison", {}).get("fp32_bitwise_equal") == bool(contrast_exact), path,
                                 "Graph qualification's contrast-bit diagnostic disagrees with raw observations.")
                    self.require(row.get("passed") == bool(derived["exact_fp32"] and contrast_exact and restored and not row.get("failures")),
                                 path, "Graph qualification's strict pass flag disagrees with raw observations and restoration.")
                    row_identities = row.get("identities", {})
                    self.require(all(row_identities.get(name) == value for name, value in summary.get("identities", {}).items()),
                                 path, "A graph qualification case differs from its summary's source or checkpoint identity.")
                item.update(contract_passed=bool(same_reference and derived["contract_passed"] and restored),
                            exact_fp32=derived["exact_fp32"], comparison=derived,
                            arrays=row.get("arrays"), arrays_sha256=row.get("arrays_sha256"))
            valid_identity = len(self.failures) == before_failures
            role_result["contract_passed"] = valid_identity and len(role_result["cases"]) == 4 and all(row["contract_passed"] for row in role_result["cases"])
            role_result["all_exact_fp32"] = valid_identity and len(role_result["cases"]) == 4 and all(row["exact_fp32"] for row in role_result["cases"])
            if mode.startswith("native_graph"):
                role_result["independent_full_native_reference"] = mode == "native_graph"
                role_result["packed_readout_control"] = mode == "native_graph_packed"
            result["receipts"][receipt_id] = {"path": self.label(path), "sha256": file_digest(path), "schema": kind}
            for item in role_result["cases"]:
                result["cases"][(item["task"], item["group"], mode, config.get("batch"))] = bool(valid_identity and item["contract_passed"])
        return result

    def qualification(self, key, choice, folder=None, registration=None):
        folder = self.path(OUTPUTS / key / "qualification") if folder is None else Path(folder)
        extension = self.extension_qualification(key, choice, registration)
        selected_configs = {(choice[method]["mode"], choice[method]["batch"])
                            for method in ("native", "compiled")} if choice else set()
        extra_checks = {}
        for path in sorted(folder.glob("extra_*_b*.json")):
            record = self.read(path)
            arrays = self.arrays(record, path) if record else None
            if arrays is None:
                continue
            outcomes = []
            for case in record["cases"]:
                name = case["task"] + "_" + str(case["group"])
                comparison = compare_vectors(arrays[name + "_contrasts"], arrays[name + "_reference_contrasts"])
                actual, expected = arrays[name + "_actual_logits"], arrays[name + "_reference_logits"]
                delta = actual - expected
                infinity = float(np.max(np.abs(delta))) / max(1.0, float(np.max(np.abs(expected))))
                norm = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(expected)))
                argmax = bool(np.array_equal(actual.argmax(1), expected.argmax(1)))
                passed = comparison["passed"] and infinity <= TOLERANCE and norm <= TOLERANCE and argmax
                self.compare_report(case, dict(comparison, passed=passed), path)
                self.require(case.get("argmax_equal") == argmax, path, "Additional-batch argmax flag differs from raw arrays.")
                extra_checks[(case["task"], case["group"], record["mode"], record["batch"])] = bool(passed)
                outcomes.append(passed)
            self.require(len(outcomes) == 4 and record.get("passed") == all(outcomes), path,
                         "Additional-batch qualification aggregate is incomplete or inconsistent.")
        cases = []
        for task in ("ioi", "colors"):
            for group in range(2):
                path = folder / (task + "_" + str(group) + ".json")
                record = self.read(path)
                arrays = self.arrays(record, path) if record else None
                passed = selected_passed = shared_passed = False
                if record and arrays is not None:
                    reused = record.get("reference_reuse")
                    if reused:
                        reused_path = self.path(reused["path"])
                        self.require(reused_path.is_file() and file_digest(reused_path) == reused["sha256"], path,
                                     "Reused canonical qualification arrays changed.")
                        if reused_path.is_file():
                            with np.load(reused_path, allow_pickle=False) as earlier:
                                self.require(all(np.array_equal(arrays[name], earlier[name]) for name in
                                                 ("masks", "reference_logits", "reference_contrasts")), path,
                                             "Qualification changed the reused masks or original canonical observations.")
                    expected = arrays["reference_contrasts"]
                    reference_logits = arrays["reference_logits"]
                    derived_rows = []
                    observed_modes = sorted({row["mode"] for row in record.get("comparisons", [])})
                    self.require(set(MODES[:8]).issubset(observed_modes), path,
                                 "The qualification record omits a core execution mode.")
                    for mode in observed_modes:
                        for batch in ((1,) if mode.startswith("canonical_") else (1, 4)):
                            rows = [row for row in record.get("comparisons", [])
                                    if row.get("mode") == mode and row.get("batch") == batch]
                            if not self.require(len(rows) == 1, path, "A qualification mode/batch comparison is missing or duplicated."):
                                continue
                            saved = rows[0]
                            name = mode + "_b" + str(batch)
                            comparison = compare_vectors(arrays[name + "_contrasts"], expected)
                            delta = arrays[name + "_logits"] - reference_logits
                            infinity = float(np.max(np.abs(delta))) / max(1.0, float(np.max(np.abs(reference_logits))))
                            norm = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(reference_logits)))
                            argmax = bool(np.array_equal(arrays[name + "_logits"].argmax(1), reference_logits.argmax(1)))
                            passed_here = comparison["passed"] and infinity <= TOLERANCE and norm <= TOLERANCE and argmax
                            self.compare_report(saved, dict(comparison, passed=passed_here), path)
                            for field, value in (("full_scaled_infinity", infinity), ("full_scaled_l2", norm)):
                                self.require(np.isclose(saved.get(field, np.inf), value, rtol=1e-9, atol=1e-12), path,
                                             "A full-vocabulary qualification error differs from raw arrays.")
                            self.require(saved.get("argmax_equal") == argmax, path, "A qualification argmax flag differs from raw logits.")
                            derived_rows.append({"mode": mode, "batch": batch, "passed": passed_here})
                    restored = record.get("state_restored") is True and record.get("temporary_restoration_passed") is True
                    expected_count = sum(1 if mode.startswith("canonical_") else 2 for mode in observed_modes)
                    passed = len(derived_rows) == expected_count and restored and all(row["passed"] for row in derived_rows)
                    checks = {(row["mode"], row["batch"]): row["passed"] for row in derived_rows}
                    checks.update({(mode, batch): value for (other_task, other_group, mode, batch), value in extra_checks.items()
                                   if other_task == task and other_group == group})
                    checks.update({(mode, batch): value for (other_task, other_group, mode, batch), value in extension["cases"].items()
                                   if other_task == task and other_group == group})
                    selected_passed = bool(selected_configs) and restored and all(checks.get(config) is True for config in selected_configs)
                    shared_config = (choice["shared"]["mode"], choice["shared"]["batch"]) if choice and choice.get("shared") else None
                    shared_passed = restored and checks.get(shared_config) is True
                    self.require(record.get("passed") == passed, path, "Qualification aggregate differs from its raw comparisons.")
                cases.append({"task": task, "group": group, "present": record is not None,
                              "all_modes_passed": passed, "selected_modes_passed": selected_passed,
                              "shared_mode_passed": shared_passed})
        primary_extension = all(row["contract_passed"] for role, row in extension["roles"].items() if role in ("native", "compiled"))
        shared_extension = extension["roles"].get("shared", {}).get("contract_passed", True)
        return {"cases": cases, "all_modes_passed": all(row["all_modes_passed"] for row in cases),
                "selected_modes_passed": all(row["selected_modes_passed"] for row in cases) and primary_extension,
                "shared_mode_passed": all(row["shared_mode_passed"] for row in cases) and shared_extension,
                "extension_qualification": {"receipts": extension["receipts"], "roles": extension["roles"]}}

    def canonical(self, path, masks):
        record = self.read(path)
        arrays = self.arrays(record, path) if record else None
        if arrays is None:
            return None
        self.require(np.array_equal(arrays["masks"], masks), path, "Canonical masks differ from the generated proposal bank.")
        self.require(arrays["contrasts"].shape == (len(masks),), path, "Canonical contrast vector has an invalid shape.")
        self.require(arrays["full_logits"].ndim == 1 and np.isfinite(arrays["full_logits"]).all(), path,
                     "Canonical full-model readout is invalid.")
        self.require(np.isfinite(arrays["contrasts"]).all(), path, "Canonical contrasts contain nonfinite observations.")
        self.require(record.get("candidate_count") == len(masks), path, "Canonical candidate count differs from its arrays.")
        return arrays

    def request_cell(self, path, metadata, masks, canonical, config):
        record = self.read(path)
        summary = dict(metadata, present=record is not None, completed=False, qualified=False, seconds=None)
        if record is None:
            return summary
        self.metadata(record, path, metadata)
        if not record.get("completed", False):
            self.require(record.get("qualified") is False, path, "An incomplete request is marked qualified.")
            summary["error_type"] = record.get("error_type")
            return summary
        arrays = self.arrays(record, path)
        if arrays is None or canonical is None:
            return summary
        count = metadata["candidates"]
        self.require(np.array_equal(arrays["masks"], masks[:count]), path, "Measured masks differ from the frozen proposal prefix.")
        self.require(np.array_equal(arrays["reference"], canonical["contrasts"][:count]), path,
                     "The request's reference vector differs from the independent canonical bank.")
        comparison = compare_vectors(arrays["contrasts"], canonical["contrasts"][:count])
        self.compare_report(record.get("comparison", {}), comparison, path)
        restored = (record["after_allocated_bytes"] <= record["before_allocated_bytes"] + RESTORATION_ALLOWANCE)
        self.require(record.get("temporary_restoration_passed") == restored, path,
                     "Saved temporary-restoration flag differs from allocation measurements.")
        mode_matches = (record.get("mode") == config["mode"] or config["mode"] in MODE_ALIASES
                        and record.get("mode") == MODE_ALIASES[config["mode"]])
        self.require(mode_matches and record.get("candidate_batch") == config["batch"], path,
                     "The request uses a different mode or batch from the registered development choice.")
        qualified = comparison["passed"] and restored and record.get("state_restored") is True
        if "pretrained_configuration_qualification_passed" in record:
            qualified = qualified and record["pretrained_configuration_qualification_passed"] is True
        elif "pretrained_mode_qualification_passed" in record:
            qualified = qualified and record["pretrained_mode_qualification_passed"] is True
        self.require(record.get("qualified") == qualified, path, "Request qualification differs from reconstructed checks.")
        seconds = record.get("seconds")
        finite_seconds = isinstance(seconds, (float, int)) and np.isfinite(seconds) and seconds >= 0
        self.require(finite_seconds, path, "A completed request has no finite nonnegative duration.")
        phase = sum(record[name] for name in ("preparation_seconds", "evaluation_seconds", "cleanup_seconds"))
        self.require(np.isclose(phase, seconds, rtol=1e-8, atol=1e-8), path,
                     "Request phase clocks do not sum to the complete request clock.")
        summary.update(completed=True, qualified=bool(qualified), seconds=float(seconds),
                       maximum_contrast_error=comparison["absolute"], counters=record.get("counters", {}),
                       requested_mode=config["mode"], observed_mode=record.get("mode"),
                       dispatch_alias_observed=record.get("mode") != config["mode"])
        return summary

    def heldout(self, arrays, record, records, path, contrast_name, target_name):
        metrics = heldout_metrics(arrays["heldout_logits"], arrays["full_logits"], records)
        self.require(np.array_equal(arrays[contrast_name], metrics["contrasts"]), path,
                     "Saved held-out contrasts differ from full-vocabulary readouts.")
        self.require(np.array_equal(arrays[target_name], metrics["targets"]), path,
                     "Saved full-model targets differ from full-vocabulary readouts.")
        self.require(record.get("correctness") == metrics["correctness"], path,
                     "Saved behavioral or argmax fields differ from raw readouts.")
        return metrics

    def search_cell(self, path, metadata, masks, canonical, targets, group, config):
        record = self.read(path)
        summary = dict(metadata, present=record is not None, completed=False, qualified=False, seconds=None)
        if record is None:
            return summary, None
        self.metadata(record, path, metadata)
        arrays = self.arrays(record, path)
        if arrays is None or canonical is None or targets is None:
            return summary, None
        identical = bool(np.array_equal(arrays["masks"], masks))
        self.require(record.get("proposal_bank_identical") == identical, path,
                     "Saved proposal identity flag differs from raw masks.")
        self.require(np.array_equal(arrays["canonical_discovery"], canonical), path,
                     "Search canonical contrasts differ from independent saved reference banks.")
        self.require(np.array_equal(arrays["targets"], targets), path,
                     "Search discovery targets differ from native full-model readouts.")
        adaptive = record.get("adaptive")
        trace = None
        if adaptive is not None:
            trace = replay_adaptive(arrays["discovery_contrasts"], arrays["targets"], arrays)
            self.require(adaptive.get("enabled") is True and adaptive.get("rejection_certificates_passed") == trace["passed"], path,
                         "Adaptive rejection certificate differs from the independently replayed trace.")
            for name in ("candidate_prompt_evaluations", "candidates_decided", "fully_scored_candidates", "rejected_candidates"):
                self.require(adaptive.get(name) == trace[name], path, "Adaptive work count differs from raw observations: " + name)
            observed = np.isfinite(arrays["discovery_contrasts"])
            comparison = compare_vectors(arrays["discovery_contrasts"][observed], canonical[observed])
            objective, selected = trace["objective"], trace["selected_index"]
        else:
            comparison = compare_vectors(arrays["discovery_contrasts"], canonical)
            objective = np.mean((arrays["discovery_contrasts"] - arrays["targets"][:, None]) ** 2, axis=0)
            selected = int(np.argmin(objective))
        if identical:
            self.compare_report(record.get("candidate_comparison", {}), comparison, path)
        self.require(np.array_equal(arrays["objective"], objective, equal_nan=True), path, "Search objective differs from its raw discovery contrasts.")
        self.require(record.get("selected_index") == selected, path, "Search selection does not use the first exact argmin.")
        canonical_selected = int(np.argmin(np.mean((canonical - targets[:, None]) ** 2, axis=0)))
        selection_matches = selected == canonical_selected
        self.require(record.get("selected_matches_full_canonical") == selection_matches, path,
                     "Saved full-canonical selection flag differs from the native objective.")
        self.require(np.array_equal(arrays["selected_mask"], arrays["masks"][selected]), path,
                     "Selected mask differs from the recorded selected candidate.")
        self.require(np.isclose(record.get("selected_objective", np.inf), objective[selected], rtol=1e-12, atol=1e-12),
                     path, "Saved selected objective differs from raw observations.")
        audits = record.get("independent_validation", [])
        selected_checks = []
        for index in range(2):
            check = compare_vectors([arrays["discovery_contrasts"][index, selected]], [canonical[index, selected]])
            saved_passed = len(audits) == 2 and audits[index].get("passed") is True
            selected_checks.append(dict(check, passed=check["passed"] and saved_passed))
            self.require(len(audits) == 2, path, "Independent selected-circuit discovery checks are missing.")
        metrics = self.heldout(arrays, record, group["heldout"], path, "heldout_contrasts", "heldout_targets")
        method_logits = arrays["heldout_method_logits"]
        self.require(method_logits.shape == arrays["heldout_logits"].shape, path,
                     "Held-out method readouts lack the declared full vocabulary.")
        saved_checks = record.get("heldout_method_comparisons", [])
        heldout_checks = []
        for index, prompt in enumerate(group["heldout"]):
            first, second = prompt["labels"]
            logits = method_logits[index]
            reference = arrays["heldout_logits"][index]
            check = compare_vectors([float(logits[first] - logits[second])], [metrics["contrasts"][index]])
            delta = logits - reference
            infinity = float(np.max(np.abs(delta))) / max(1.0, float(np.max(np.abs(reference))))
            norm = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(reference)))
            argmax = int(logits.argmax()) == int(reference.argmax())
            passed = check["passed"] and infinity <= TOLERANCE and norm <= TOLERANCE and argmax
            heldout_checks.append(passed)
            if self.require(len(saved_checks) == 2, path, "Held-out method validation checks are missing."):
                self.compare_report(saved_checks[index], dict(check, passed=passed), path)
                self.require(saved_checks[index].get("argmax_equal") == argmax, path,
                             "Held-out argmax agreement differs from raw readouts.")
        restored = record.get("temporary_restoration_passed") is True and record.get("state_restored") is True
        qualified = (restored and identical and comparison["passed"] and selection_matches
                     and (trace is None or trace["passed"])
                     and all(row["passed"] for row in selected_checks) and all(heldout_checks))
        self.require(record.get("qualified") == qualified, path, "Search qualification differs from reconstructed checks.")
        mode_matches = (record.get("mode") == config["mode"] or config["mode"] in MODE_ALIASES
                        and record.get("mode") == MODE_ALIASES[config["mode"]])
        self.require(mode_matches and record.get("batch") == config["batch"], path,
                     "Search uses a different mode or batch from the registered development choice.")
        seconds = record.get("seconds")
        self.require(isinstance(seconds, (int, float)) and np.isfinite(seconds) and seconds >= 0, path,
                     "Search duration is not finite and nonnegative.")
        summary.update(completed=True, qualified=bool(qualified), seconds=float(seconds), selected_index=selected,
                       selected_correct=metrics["selected_correct"], full_correct=metrics["full_correct"],
                       prompts=metrics["prompts"], contrast_mse=metrics["contrast_mse"],
                       maximum_contrast_error=comparison["absolute"], heldout_argmax_checks_passed=all(heldout_checks),
                       selected_matches_full_canonical=selection_matches,
                       adaptive=None if trace is None else {name: value for name, value in trace.items() if name != "objective"})
        return summary, arrays

    def group(self, key, task, group, choice, registration_sha):
        index = group["group"]
        folder = self.path(OUTPUTS / key / task / ("group_" + str(index).zfill(2)))
        score_record = self.read(folder / "ranking.json")
        geometry = MODEL_GEOMETRY[key]
        nodes = geometry["layers"] * (geometry["heads"] + 1)
        scores = np.asarray(score_record["scores"], float) if score_record else None
        if score_record:
            self.require(scores.shape == (nodes,) and np.isfinite(scores).all(), folder / "ranking.json",
                         "Proposal scores do not match the declared component interface.")
            self.require(score_record.get("discovery_only") is True, folder / "ranking.json",
                         "Proposal provenance is missing its discovery-only declaration.")
        result = {"group": index, "bank_cells": [], "search_cells": [], "behavior": [],
                  "shared_bank_cells": [], "shared_search_cells": [], "adaptive_search_cells": [],
                  "search_selections_equal": None, "shared_search_selections_equal": None,
                  "adaptive_search_selections_equal": None,
                  "complete_marker": False}
        references, bank_masks, target_vectors = {}, {}, {}
        common_full = None
        for fraction in FRACTIONS:
            bank_path = folder / ("bank_" + str(fraction) + ".npz")
            if not bank_path.is_file():
                self.missing.add(self.label(bank_path))
                masks = None
            else:
                with np.load(bank_path, allow_pickle=False) as raw:
                    masks = raw["masks"].copy()
                    saved_scores = raw["scores"].copy()
                self.require(masks.shape == (1024, nodes), bank_path, "Proposal bank shape differs from the declared design.")
                self.require(np.all(masks.sum(1) == round(nodes * fraction)), bank_path, "Proposal masks violate the exact node budget.")
                self.require(len({np.packbits(mask).tobytes() for mask in masks}) == 1024, bank_path,
                             "A proposal bank contains duplicate masks.")
                if scores is not None:
                    expected = make_bank(nodes, fraction, 1024, seed_for(key, task, index, fraction), scores)
                    self.require(np.array_equal(masks, expected) and np.array_equal(saved_scores, scores), bank_path,
                                 "Saved masks or scores differ from deterministic discovery-derived generation.")
            first = self.canonical(folder / ("canonical_" + str(fraction) + ".json"), masks) if masks is not None else None
            second = self.canonical(folder / ("canonical_second_" + str(fraction) + ".json"), masks) if masks is not None else None
            canonical = np.asarray([first["contrasts"], second["contrasts"]]) if first is not None and second is not None else None
            targets = None
            if canonical is not None:
                targets = np.asarray([float(value["full_logits"][prompt["labels"][0]] - value["full_logits"][prompt["labels"][1]])
                                      for value, prompt in zip((first, second), group["discovery"])])
            references[fraction], bank_masks[fraction], target_vectors[fraction] = canonical, masks, targets
            for count in BANK_SIZES:
                for repetition in range(2):
                    for method in ("native", "compiled"):
                        name = "request_" + str(fraction) + "_" + str(count) + "_" + str(repetition) + "_" + method + ".json"
                        metadata = {"model": key, "task": task, "group": index, "fraction": fraction,
                                    "candidates": count, "repetition": repetition, "method": method,
                                    "registration_sha256": registration_sha}
                        config = choice[method] if choice else {"mode": None, "batch": None}
                        result["bank_cells"].append(self.request_cell(folder / name, metadata, masks, first, config))
            if fraction in (.20, .50):
                for repetition in range(2):
                    path = folder / ("shared_" + str(fraction) + "_" + str(repetition) + ".json")
                    metadata = {"model": key, "task": task, "group": index, "fraction": fraction,
                                "candidates": 1024, "repetition": repetition, "method": "shared",
                                "registration_sha256": registration_sha}
                    config = choice.get("shared", {"mode": None, "batch": None}) if choice else {"mode": None, "batch": None}
                    result["shared_bank_cells"].append(self.request_cell(path, metadata, masks, first, config))
            behavior_path = folder / ("behavior_" + str(fraction) + ".json")
            behavior = self.read(behavior_path)
            arrays = self.arrays(behavior, behavior_path) if behavior else None
            item = {"fraction": fraction, "completed": False, "qualified": False}
            if arrays is not None and canonical is not None:
                objective = np.mean((canonical - targets[:, None]) ** 2, axis=0)
                selected = int(np.argmin(objective))
                valid = self.require(np.array_equal(arrays["objective"], objective), behavior_path,
                                     "Density behavior objective differs from both native discovery banks.")
                valid = self.require(behavior.get("selected_index") == selected and np.array_equal(arrays["selected_mask"], masks[selected]),
                                     behavior_path, "Density selection differs from the first native argmin.") and valid
                metrics = self.heldout(arrays, behavior, group["heldout"], behavior_path, "contrasts", "targets")
                if common_full is None:
                    common_full = arrays["full_logits"]
                baseline = compare_vectors(arrays["full_logits"], common_full)
                valid = self.require(baseline["passed"] and np.array_equal(arrays["full_logits"].argmax(1), common_full.argmax(1)),
                                     behavior_path, "Full-model held-out baseline changes across densities.") and valid
                item.update(completed=True, qualified=valid, selected_index=selected,
                            selected_correct=metrics["selected_correct"], full_correct=metrics["full_correct"],
                            prompts=metrics["prompts"], contrast_mse=metrics["contrast_mse"])
            result["behavior"].append(item)
        selections = []
        selected_arrays = []
        for repetition in range(2):
            for method in ("native", "compiled"):
                path = folder / ("search_" + str(repetition) + "_" + method + ".json")
                metadata = {"model": key, "task": task, "group": index, "method": method,
                            "repetition": repetition, "registration_sha256": registration_sha}
                config = choice[method] if choice else {"mode": None, "batch": None}
                summary, arrays = self.search_cell(path, metadata, bank_masks[.10], references[.10],
                                                   target_vectors[.10], group, config)
                result["search_cells"].append(summary)
                if arrays is not None:
                    selections.append(arrays["selected_mask"])
                    selected_arrays.append(arrays)
                    if common_full is not None:
                        baseline = compare_vectors(arrays["full_logits"], common_full)
                        self.require(baseline["passed"] and np.array_equal(arrays["full_logits"].argmax(1), common_full.argmax(1)),
                                     path, "Search full-model baseline differs from the independent density study.")
        if len(selections) == 4:
            result["search_selections_equal"] = all(np.array_equal(mask, selections[0]) for mask in selections[1:])
            if result["search_selections_equal"]:
                for arrays in selected_arrays[1:]:
                    comparison = compare_vectors(arrays["heldout_logits"], selected_arrays[0]["heldout_logits"])
                    self.require(comparison["passed"] and np.array_equal(arrays["heldout_logits"].argmax(1), selected_arrays[0]["heldout_logits"].argmax(1)),
                                 folder, "The same selected circuit has inconsistent independent held-out readouts.")
        shared_selections = []
        for repetition in range(2):
            path = folder / ("search_" + str(repetition) + "_shared.json")
            metadata = {"model": key, "task": task, "group": index, "method": "shared",
                        "repetition": repetition, "registration_sha256": registration_sha}
            config = choice.get("shared", {"mode": None, "batch": None}) if choice else {"mode": None, "batch": None}
            summary, arrays = self.search_cell(path, metadata, bank_masks[.10], references[.10],
                                               target_vectors[.10], group, config)
            result["shared_search_cells"].append(summary)
            if arrays is not None:
                shared_selections.append(arrays["selected_mask"])
        if len(shared_selections) == 2 and len(selections) == 4:
            result["shared_search_selections_equal"] = all(np.array_equal(mask, selections[0]) for mask in shared_selections)
        adaptive_selections = []
        for repetition in range(2):
            path = folder / ("search_" + str(repetition) + "_shared_adaptive.json")
            metadata = {"model": key, "task": task, "group": index, "method": "shared_adaptive",
                        "repetition": repetition, "registration_sha256": registration_sha}
            config = choice.get("shared", {"mode": None, "batch": None}) if choice else {"mode": None, "batch": None}
            summary, arrays = self.search_cell(path, metadata, bank_masks[.10], references[.10],
                                               target_vectors[.10], group, config)
            result["adaptive_search_cells"].append(summary)
            if arrays is not None:
                adaptive_selections.append(arrays["selected_mask"])
        if len(adaptive_selections) == 2 and len(selections) == 4:
            result["adaptive_search_selections_equal"] = all(np.array_equal(mask, selections[0]) for mask in adaptive_selections)
        marker = self.read(folder / "complete.json")
        if marker:
            self.metadata(marker, folder / "complete.json", {"model": key, "task": task, "group": index})
            result["complete_marker"] = marker.get("complete") is True
        return result

    def development(self, key, folder=None):
        folder = self.path(OUTPUTS / key / "development") if folder is None else Path(folder)
        geometry = MODEL_GEOMETRY[key]
        masks = make_bank(geometry["layers"] * (geometry["heads"] + 1), .10, 256,
                          seed_for("development", key))
        canonical_path = folder / "canonical.json"
        canonical = self.canonical(canonical_path, masks) if canonical_path.exists() else None
        cells = []
        for path in sorted(folder.glob("*_b*.json")):
            value = self.read(path)
            if value is None:
                continue
            name, batch = path.stem.rsplit("_b", 1)
            if canonical is not None:
                self.request_cell(path, {"model": key, "stage": "development", "fraction": .10, "candidates": 256},
                                  masks, canonical, {"mode": name, "batch": int(batch)})
            provenance = self.development_provenance(value, path, masks, canonical) if "cells_provenance" in value else None
            cells.append({"path": self.label(path), "requested_mode": name,
                          "observed_mode": value.get("mode"),
                          "mode_label": "observed_dispatch_alias" if value.get("mode") != name else "requested_mode_recorded",
                          "completed": value.get("completed", False), "qualified": value.get("qualified", False),
                          "seconds": value.get("seconds"), "comparison": value.get("comparison"),
                          "counters": value.get("counters", {}), "repetition_provenance": provenance})
        return cells

    def development_provenance(self, record, path, masks, canonical):
        """Check that a published development mean retains both raw repetitions."""
        links = record.get("cells_provenance", [])
        valid = self.require(isinstance(links, list) and len(links) == 2, path,
                             "A development aggregate must bind both raw repetitions.")
        rows, seen = [], set()
        for link in links:
            source_path, source = self.bound_record(link, path)
            if source is None:
                valid = False
                continue
            mode = record.get("mode")
            if mode in PACKED_PROFILE_CONFIGS:
                profile, sharing = PACKED_PROFILE_CONFIGS[mode]
                config_matches = (source.get("profile") == profile and source.get("sharing") is sharing
                                  and source.get("slab") == record.get("candidate_batch"))
                if mode.startswith("packed_graph_"):
                    config_matches = config_matches and source.get("operator_backend") == "graph" and source.get("operator_engine_enabled") is True
                else:
                    config_matches = config_matches and source.get("operator_backend") in (None, "eager", "eager_native") and source.get("operator_engine_enabled") is not True
            elif mode in ("canonical_cached_transport", "canonical_shared_transport"):
                config_matches = (source.get("profile") == mode
                                  and source.get("sharing") is (mode == "canonical_shared_transport")
                                  and source.get("slab") == 1)
            else:
                config_matches = source.get("mode") == mode and source.get("candidate_batch") == record.get("candidate_batch")
            valid = self.require(config_matches, source_path,
                                 "A development aggregate binds a repetition from another execution configuration.") and valid
            identity = (self.label(source_path), file_digest(source_path))
            valid = self.require(identity not in seen, path, "A development aggregate reuses one repetition twice.") and valid
            seen.add(identity)
            arrays = self.arrays(source, source_path)
            if arrays is None or canonical is None:
                valid = False
                continue
            reference = arrays.get("reference", arrays.get("reference_contrasts"))
            same = (np.array_equal(arrays.get("masks"), masks)
                    and np.array_equal(reference, canonical["contrasts"]))
            valid = self.require(same, source_path, "A development repetition changed its proposal bank or original contrast vector.") and valid
            comparison = compare_vectors(arrays.get("contrasts"), canonical["contrasts"])
            restored = self.restored_observation(source, source_path)
            completed = source.get("completed") is True
            seconds = source.get("seconds")
            timed = isinstance(seconds, (int, float)) and np.isfinite(seconds) and seconds >= 0
            valid = self.require(timed, source_path, "A development repetition lacks a finite complete request duration.") and valid
            phases = source.get("phases")
            graph_phase_gap = None
            if isinstance(phases, dict):
                raw_phases = phases
                finite_raw = all(isinstance(value, (int, float)) and np.isfinite(value) and value >= 0 for value in raw_phases.values())
                graph_phase_gap = seconds - sum(raw_phases.values()) if timed and finite_raw else None
                valid = self.require(graph_phase_gap is not None and graph_phase_gap >= -1e-8, source_path,
                                     "Graph subphase clocks exceed the complete request duration.") and valid
                preparation, cleanup = raw_phases.get("preparation_seconds"), raw_phases.get("cleanup_seconds")
                residual = seconds - preparation - cleanup if timed and isinstance(preparation, (int, float)) and isinstance(cleanup, (int, float)) else None
                phases = {"preparation_seconds": preparation, "evaluation_seconds": residual,
                          "cleanup_seconds": cleanup}
            else:
                phases = {name: source.get(name) for name in ("preparation_seconds", "evaluation_seconds", "cleanup_seconds")}
            finite_phases = all(isinstance(value, (int, float)) and np.isfinite(value) and value >= 0 for value in phases.values())
            valid = self.require(finite_phases and timed and np.isclose(sum(phases.values()), seconds, rtol=1e-8, atol=1e-8),
                                 source_path, "A raw development repetition's phase clocks do not sum to its complete clock.") and valid
            if not rows:
                aggregate_arrays = self.arrays(record, path)
                valid = self.require(aggregate_arrays is not None
                                     and np.array_equal(aggregate_arrays.get("masks"), arrays.get("masks"))
                                     and np.array_equal(aggregate_arrays.get("contrasts"), arrays.get("contrasts")),
                                     path, "Aggregate observations differ from the retained first repetition.") and valid
            rows.append({"path": self.label(source_path), "sha256": file_digest(source_path),
                         "completed": completed, "contract_qualified": bool(completed and comparison["passed"] and restored),
                         "seconds": seconds, "phases": phases,
                         "graph_subphase_unassigned_seconds": graph_phase_gap})
        valid_clocks = (len(rows) == 2 and all(isinstance(row["seconds"], (int, float)) and np.isfinite(row["seconds"])
                                             and all(isinstance(value, (int, float)) and np.isfinite(value)
                                                     for value in row["phases"].values()) for row in rows))
        if valid_clocks:
            mean = float(np.mean([row["seconds"] for row in rows]))
            valid = self.require(np.isclose(record.get("seconds", np.inf), mean, rtol=1e-9, atol=1e-9), path,
                                 "The development aggregate duration is not the mean of both repetitions.") and valid
            for name in ("preparation_seconds", "evaluation_seconds", "cleanup_seconds"):
                expected = float(np.mean([row["phases"][name] for row in rows]))
                valid = self.require(np.isclose(record.get(name, np.inf), expected, rtol=1e-9, atol=1e-9), path,
                                     "A development aggregate phase is not the mean of both repetitions: " + name) and valid
        return {"verified": bool(valid and len(rows) == 2), "repetitions": rows,
                "all_raw_repetitions_qualified": bool(len(rows) == 2 and all(row["contract_qualified"] for row in rows)),
                "statistical_role": "Two exposed timing repetitions, not independent workflow groups."}

    def numerical_diagnostic(self, inputs):
        path = self.path(STUDY / "numerical_diagnostic_v1.json")
        record = self.read(path, required=False)
        arrays_path = path.with_suffix(".npz")
        if record is None or not arrays_path.is_file():
            return None
        with np.load(arrays_path, allow_pickle=False) as arrays:
            state = float(np.max(np.abs(arrays["native_state"] - arrays["compiled_state"])))
            row = float(np.max(np.abs(arrays["native_logits"] - arrays["row_logits"])))
            full = float(np.max(np.abs(arrays["native_logits"] - arrays["full_shape_logits"])))
            self.require(record.get("final_state_maximum") == state
                         and record.get("readout_row_shape_maximum") == row
                         and record.get("readout_full_shape_maximum") == full, path,
                         "Saved native-readout diagnosis differs from its raw vectors.")
            if inputs is not None:
                first, second = inputs["tasks"]["ioi"]["development"][0]["discovery"][0]["labels"]
                for name, array in (("native_contrast", "native_logits"), ("row_contrast", "row_logits"),
                                    ("compiled_contrast", "compiled_logits")):
                    self.require(record.get(name) == float(arrays[array][0, first] - arrays[array][0, second]), path,
                                 "Saved diagnostic answer contrast differs from its raw vocabulary logits.")
            self.require(record.get("stable_native_contrast") == float(arrays["stable_native"][0])
                         and record.get("stable_compiled_contrast") == float(arrays["stable_compiled"][0]), path,
                         "Diagnostic alternative-readout scalars differ from their preserved observations.")
        self.require(record.get("registered_absolute_tolerance") == TOLERANCE
                     and record.get("threshold_changed") is False, path, "The diagnostic changed its declared numerical contract.")
        return {"saved_report": record, "arrays_sha256": file_digest(arrays_path),
                "interpretation": "Exposed pre-confirmation diagnosis. The current array checksum is inventoried; its original runtime source was not separately snapshotted."}

    def budget_cell(self, key, task, group, method, choice, limits, registration_sha):
        folder = self.path(OUTPUTS / key / task / ("group_" + str(group["group"]).zfill(2)))
        path = folder / ("budget_" + method + ".json")
        record = self.read(path)
        result = {"model": key, "task": task, "group": group["group"], "method": method,
                  "present": record is not None, "finalized": False, "qualified": False,
                  "completed_candidates": None, "qualified_candidates": None, "seconds": None}
        if record is None:
            return result
        self.metadata(record, path, {"model": key, "task": task, "group": group["group"], "method": method,
                                     "registration_sha256": registration_sha, "limits": limits})
        config = choice.get(method, {}) if choice else {}
        self.require(record.get("mode") == config.get("mode") and record.get("batch") == config.get("batch"), path,
                     "Fixed-budget production differs from its frozen development configuration.")
        production_path = folder / ("budget_" + method + ".production.json")
        production = self.read(production_path)
        if production:
            for name, value in production.items():
                if name not in ("schema", "completed"):
                    self.require(record.get(name) == value, path, "Final fixed-budget result differs from preserved production: " + name)
        arrays = self.arrays(record, path)
        canonical_path = folder / ("budget_" + method + "_canonical.json")
        canonical = self.read(canonical_path)
        canonical_arrays = self.arrays(canonical, canonical_path) if canonical else None
        if arrays is None or canonical is None or canonical_arrays is None:
            return result
        self.require(record.get("canonical_comparison") == canonical, path,
                     "The final result differs from its independent canonical prefix report.")
        self.require(canonical.get("production_arrays_sha256") == record["arrays_sha256"], canonical_path,
                     "Canonical prefix audit binds a different production array identity.")
        self.require(record.get("canonical_arrays") == canonical["arrays"]
                     and record.get("canonical_arrays_sha256") == canonical["arrays_sha256"], path,
                     "The final result binds a different canonical array identity.")
        count = record["completed_candidates"]
        cap, chunk = limits["candidate_cap"], limits["chunk_candidates"]
        self.require(isinstance(count, int) and 0 <= count <= cap and count % chunk == 0, path,
                     "Completed capacity is outside the registered candidate cap or chunk grid.")
        masks, completed = arrays["masks"], arrays["completed_masks"]
        self.require(np.array_equal(completed, masks[:count]), path, "Completed masks are not the preserved proposal prefix.")
        self.require(arrays["discovery_contrasts"].shape == (2, count), path,
                     "Fixed-budget discovery outputs do not cover the completed prefix.")
        geometry = MODEL_GEOMETRY[key]
        nodes = geometry["layers"] * (geometry["heads"] + 1)
        proposal_digest = None
        if len(masks):
            expected = make_bank(nodes, limits["fraction"], cap,
                                 seed_for(key, task, group["group"], limits["fraction"]), arrays["scores"])
            self.require(np.array_equal(masks, expected), path, "Fixed-budget proposals differ from deterministic discovery generation.")
            proposal_digest = hashlib.sha256(masks.tobytes()).hexdigest()
        if count:
            objective = np.mean((arrays["discovery_contrasts"] - arrays["targets"][:, None]) ** 2, axis=0)
            self.require(np.isfinite(objective).all() and np.array_equal(objective, arrays["objective"]), path,
                         "Fixed-budget objective differs from the complete raw prefix.")
            selected = int(np.argmin(objective))
            self.require(record.get("selected_index") == selected and np.array_equal(arrays["selected_mask"], masks[selected]), path,
                         "Fixed-budget selected candidate differs from the first exact argmin.")
        else:
            selected = None
            self.require(record.get("selected_index") is None and arrays["selected_mask"].size == 0, path,
                         "Zero completed candidates produced a selected circuit.")
        checks = []
        for saved in record.get("selected_native_checks", []):
            index, stage = saved["context"], saved["stage"]
            prompts = group["discovery"] if stage == "discovery" else group["heldout"]
            actual = arrays["selected_discovery_method_logits"] if stage == "discovery" else arrays["heldout_method_logits"]
            native = arrays["selected_discovery_native_logits"] if stage == "discovery" else arrays["heldout_native_logits"]
            derived = budget_logit_comparison(actual[index], native[index], prompts[index]["labels"])
            if stage == "discovery" and selected is not None:
                first, second = prompts[index]["labels"]
                bank_check = compare_vectors([arrays["discovery_contrasts"][index, selected]],
                                             [float(native[index, first] - native[index, second])])
                self.compare_report(saved.get("bank_selected_contrast", {}), bank_check, path)
                derived["passed"] = derived["passed"] and bank_check["passed"]
            self.compare_report(saved, derived, path)
            self.require(saved.get("contrast_absolute") == derived["contrast_absolute"]
                         and saved.get("argmax_equal") == derived["argmax_equal"], path,
                         "Fixed-budget selected readout contrast or argmax differs from raw vectors.")
            checks.append(derived["passed"])
        selected_passed = selected is not None and len(checks) == 4 and all(checks)
        self.require(record.get("selected_checks_passed") == selected_passed, path,
                     "Fixed-budget selected qualification differs from raw checks.")
        correctness = []
        if selected is not None and len(record.get("correctness", [])) == 2:
            for index, prompt in enumerate(group["heldout"]):
                target = int(prompt["labels"][0])
                correctness.append({"selected": int(arrays["heldout_native_logits"][index].argmax()) == target,
                                    "method": int(arrays["heldout_method_logits"][index].argmax()) == target,
                                    "full": int(arrays["full_heldout_logits"][index].argmax()) == target, "target": target})
            self.require(record.get("correctness") == correctness, path,
                         "Fixed-budget held-out behavior differs from raw full-vocabulary outputs.")
        self.require(np.array_equal(canonical_arrays["masks"], completed)
                     and np.array_equal(canonical_arrays["observed_contrasts"], arrays["discovery_contrasts"], equal_nan=True),
                     canonical_path, "Canonical prefix does not audit the preserved production observations.")
        reconstructed = np.full((2, count), np.nan)
        for saved in canonical.get("chunks", []):
            chunk_path = self.path(saved["record"])
            chunk_record = self.read(chunk_path)
            self.require(chunk_record is not None and file_digest(chunk_path) == saved["sha256"], canonical_path,
                         "A canonical prefix chunk JSON identity changed.")
            chunk_arrays = self.arrays(chunk_record, chunk_path) if chunk_record else None
            if chunk_arrays is not None:
                start, end, context = saved["start"], saved["end"], saved["discovery_context"]
                self.require(np.array_equal(chunk_arrays["masks"], completed[start:end]), chunk_path,
                             "Canonical prefix chunk masks differ from the completed interval.")
                reconstructed[context, start:end] = chunk_arrays["contrasts"]
        self.require(np.array_equal(reconstructed, canonical_arrays["canonical_contrasts"], equal_nan=True), canonical_path,
                     "Canonical full prefix differs from its independently saved chunk vectors.")
        comparisons = [compare_vectors(arrays["discovery_contrasts"][index], reconstructed[index]) for index in range(2)]
        if count:
            self.require(len(canonical.get("comparisons", [])) == 2, canonical_path, "A completed prefix lacks both discovery comparisons.")
            for saved, derived in zip(canonical.get("comparisons", []), comparisons):
                self.compare_report(saved, derived, canonical_path)
        canonical_passed = (count > 0 and canonical.get("error") is None and all(row["passed"] for row in comparisons)
                            and canonical.get("temporary_restoration_passed") is True and canonical.get("state_restored") is True)
        self.require(canonical.get("passed") == canonical_passed, canonical_path,
                     "Canonical prefix qualification differs from reconstructed full-prefix checks.")
        seconds = record["seconds"]
        conforms = np.isfinite(seconds) and seconds <= limits["seconds_per_method"]
        self.require(record.get("budget_conforms") == conforms, path, "Budget conformance differs from the complete production clock.")
        restored = record["after_allocated_bytes"] <= record["before_allocated_bytes"] + RESTORATION_ALLOWANCE
        self.require(record.get("temporary_restoration_passed") == restored, path, "Budget allocation restoration differs from saved measurements.")
        qualified = (count > 0 and record.get("error") is None and conforms and selected_passed and restored
                     and record.get("state_restored") is True and canonical_passed)
        self.require(record.get("qualified") == qualified and record.get("qualified_candidates") == (count if qualified else 0), path,
                     "Fixed-budget qualified capacity differs from reconstructed checks.")
        self.require(record.get("cap_hit") == (count == cap), path, "Budget cap-hit flag differs from completed counts.")
        phases = record.get("phases", {})
        self.require(bool(phases) and all(np.isfinite(value) and value >= 0 for value in phases.values())
                     and sum(phases.values()) <= seconds + .05, path, "Budget phase clocks are invalid or exceed the complete clock.")
        sessions = canonical.get("research_sessions", [])
        research_seconds = sum(row["seconds"] for row in sessions)
        self.require(np.isclose(record.get("canonical_research_seconds", np.inf), research_seconds, rtol=1e-10, atol=1e-10), path,
                     "Complete canonical research cost differs from preserved audit sessions.")
        result.update(finalized=record.get("attempt_finalized") is True, qualified=bool(qualified),
                      completed_candidates=count, qualified_candidates=count if qualified else 0,
                      seconds=float(seconds), budget_conforms=bool(conforms), cap_hit=count == cap,
                      proposal_mask_sha256=proposal_digest, phases=phases,
                      canonical_research_seconds=research_seconds, selected_checks_passed=selected_passed,
                      correctness=correctness, error=record.get("error"), stop_reason=record.get("stop_reason"))
        return result


def audit(root=ROOT, models=("70m", "160m", "410m")):
    """Return a saved-data audit dictionary without writing or importing Torch."""
    auditor = SavedStudyAudit(root)
    models = tuple(models)
    if not models or any(key not in MODEL_GEOMETRY for key in models) or len(set(models)) != len(models):
        raise ValueError("The audit supports distinct local Pythia model keys only.")
    partial = auditor.inventory_outputs()
    inputs, registration, registration_sha, checkpoints = auditor.provenance(models)
    diagnostic = auditor.numerical_diagnostic(inputs)
    result = {
        "schema": "pythia_local_saved_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Local qualification, development, bank requests, exact search and held-out behavior.",
        "expected_groups_per_task": 8,
        "expected_request_cells": len(models) * 2 * 8 * 2 * 4 * 2 * 2,
        "expected_search_cells": len(models) * 2 * 8 * 2 * 2,
        "expected_behavior_cells": len(models) * 2 * 8 * 4,
        "expected_shared_request_cells": len(models) * 2 * 8 * 2 * 2,
        "expected_shared_search_cells": len(models) * 2 * 8 * 2,
        "expected_adaptive_search_cells": len(models) * 2 * 8 * 2,
        "registration_present": registration is not None,
        "registration_sha256": registration_sha,
        "checkpoint_identities_verified": checkpoints,
        "models": {},
        "in_progress_files": partial,
        "budget": {"status": "unqueried", "complete": False, "models": {}},
        "native_model_executions": 0,
        "numerical_diagnostic": diagnostic,
        "auditor_source_sha256": file_digest(__file__),
        "observation_filtering": "No failed or missing cells are dropped.",
        "restoration_scope": "Request allocation deltas are recomputed. Search/model-state restoration flags are source-bound saved native identity checks.",
        "selected_discovery_audit_scope": "Saved independent check flags are retained; selected errors are also reconstructed against full canonical discovery banks.",
        "sharing_extension_protocol": auditor.read(auditor.path(STUDY / "shared_extension_protocol_v1.json"), required=False),
        "adaptive_extension_protocol": auditor.read(auditor.path(STUDY / "adaptive_extension_protocol_v1.json"), required=False),
    }
    if inputs is not None:
        for task in ("ioi", "colors"):
            groups = inputs["tasks"][task]["confirmation"]
            auditor.require([group["group"] for group in groups] == list(range(8)), auditor.path(STUDY / "inputs.json"),
                            "Confirmation must contain the eight registered workflow groups.")
            all_records = [record for stage in inputs["tasks"][task].values() for group in stage
                           for record in group["discovery"] + group["heldout"]]
            auditor.require(len(all_records) == 40 and len({record["cluster"] for record in all_records}) == 40,
                            auditor.path(STUDY / "inputs.json"), "Development and confirmation clusters are not disjoint.")
        for key in models:
            choice_path = auditor.path(OUTPUTS / key / "development/choice.json")
            choice = auditor.read(choice_path)
            if registration is not None and choice is not None:
                auditor.require(choice == registration["development_choices"].get(key), choice_path,
                                "Development choice differs from the registered native/compiled configurations.")
            previous_choice = None
            if choice is not None and "previous_choice" in choice:
                previous_path, previous_choice = auditor.bound_record(choice["previous_choice"], choice_path)
            environment_path = auditor.path(OUTPUTS / key / "environment.json")
            environment = auditor.read(environment_path)
            if environment is not None:
                auditor.require(environment.get("repository") == "EleutherAI/pythia-" + key
                                and environment.get("all_parameters_cuda") is True
                                and environment.get("precision") == "FP32" and environment.get("tf32") is False,
                                environment_path, "Resident native environment differs from the declared model and precision.")
                if registration is not None:
                    spec = next(row for row in registration["checkpoint_suite"]["models"]
                                if row["repository"] == "EleutherAI/pythia-" + key)
                    auditor.require(environment.get("revision") == spec["immutable_revision"], environment_path,
                                    "The executed checkpoint differs from its registered immutable revision.")
            try:
                qualification = auditor.qualification(key, choice, registration=registration)
            except (KeyError, ValueError, TypeError, IndexError) as error:
                auditor.require(False, auditor.path(OUTPUTS / key / "qualification"), "Qualification array schema failed: " + str(error))
                qualification = {"cases": [], "all_modes_passed": False, "selected_modes_passed": False}
            development = auditor.development(key)
            archived = []
            trial_folder = auditor.path(OUTPUTS / key / "development_trials")
            for trial in sorted(trial_folder.glob("*")):
                if not trial.is_dir():
                    continue
                closure = auditor.read(trial / "closure.json", required=False)
                try:
                    old_qualification = auditor.qualification(key, None, trial / "qualification")
                    old_development = auditor.development(key, trial / "development")
                except (KeyError, ValueError, TypeError, IndexError, OSError) as error:
                    auditor.require(False, trial, "Archived development schema failed: " + str(error))
                    old_qualification, old_development = None, []
                archived.append({"trial": trial.name, "closure": closure,
                                 "qualification": old_qualification, "development_cells": old_development,
                                 "confirmation_group_contribution": 0})
            model_result = {"qualification": qualification, "development_choice": choice,
                            "development_cells": development, "archived_development_trials": archived,
                            "previous_development_choice": previous_choice,
                            "qualification_receipts": (registration or {}).get("qualification_receipts", {}).get(key, {}),
                            "environment": environment, "tasks": {}}
            model_result["development_status"] = (
                "configuration_selected" if choice else "no_qualified_configuration_observed"
                if development and not any(row["qualified"] for row in development) else "incomplete")
            budget_limits = (registration["design"]["fixed_budget"] if registration else
                             inputs["protocol"]["fixed_budget"])
            budget_methods = tuple(budget_limits.get("methods", ("native", "compiled", "shared")))
            budget_tasks = {}
            for task in ("ioi", "colors"):
                group_results = []
                budget_groups = []
                for group in inputs["tasks"][task]["confirmation"]:
                    folder = auditor.path(OUTPUTS / key / task / ("group_" + str(group["group"]).zfill(2)))
                    expected = [folder / ("request_" + str(fraction) + "_" + str(count) + "_" + str(repetition) + "_" + method + ".json")
                                for fraction in FRACTIONS for count in BANK_SIZES
                                for repetition in range(2) for method in ("native", "compiled")]
                    expected += [folder / ("search_" + str(repetition) + "_" + method + ".json")
                                 for repetition in range(2) for method in ("native", "compiled")]
                    expected += [folder / ("behavior_" + str(fraction) + ".json") for fraction in FRACTIONS]
                    expected += [folder / ("shared_" + str(fraction) + "_" + str(repetition) + ".json")
                                 for fraction in (.20, .50) for repetition in range(2)]
                    expected += [folder / ("search_" + str(repetition) + "_shared.json") for repetition in range(2)]
                    expected += [folder / ("search_" + str(repetition) + "_shared_adaptive.json") for repetition in range(2)]
                    for path in expected:
                        if not path.is_file():
                            auditor.missing.add(auditor.label(path))
                    try:
                        value = auditor.group(key, task, group, choice, registration_sha)
                    except (KeyError, ValueError, TypeError, IndexError, OSError) as error:
                        auditor.require(False, folder, "Group array or observation schema failed: " + str(error))
                        value = {"group": group["group"], "bank_cells": [], "search_cells": [], "behavior": [],
                                 "shared_bank_cells": [], "shared_search_cells": [],
                                 "adaptive_search_cells": [], "adaptive_search_selections_equal": None,
                                 "search_selections_equal": None, "shared_search_selections_equal": None,
                                 "complete_marker": False, "schema_error": str(error)}
                    group_results.append(value)
                    budget_cells = []
                    for method in budget_methods:
                        try:
                            cell = auditor.budget_cell(key, task, group, method, choice, budget_limits, registration_sha)
                        except (KeyError, ValueError, TypeError, IndexError, OSError) as error:
                            auditor.require(False, folder, "Fixed-budget array schema failed: " + str(error))
                            cell = {"method": method, "present": True, "finalized": False, "qualified": False,
                                    "completed_candidates": None, "qualified_candidates": None, "schema_error": str(error)}
                        budget_cells.append(cell)
                    identities = [cell.get("proposal_mask_sha256") for cell in budget_cells]
                    same_bank = (len(identities) == len(budget_methods) and all(identities)
                                 and len(set(identities)) == 1)
                    budget_groups.append({"group": group["group"], "cells": budget_cells,
                                          "proposal_banks_equal": bool(same_bank)})
                model_result["tasks"][task] = {"groups": group_results}
                budget_tasks[task] = {"groups": budget_groups}
            result["models"][key] = model_result
            result["budget"]["models"][key] = {"tasks": budget_tasks, "methods": list(budget_methods)}
    bank_cells = [cell for model in result["models"].values() for task in model["tasks"].values()
                  for group in task["groups"] for cell in group["bank_cells"]]
    search_cells = [cell for model in result["models"].values() for task in model["tasks"].values()
                    for group in task["groups"] for cell in group["search_cells"]]
    behaviors = [cell for model in result["models"].values() for task in model["tasks"].values()
                 for group in task["groups"] for cell in group["behavior"]]
    shared_cells = [cell for model in result["models"].values() for task in model["tasks"].values()
                    for group in task["groups"] for cell in group.get("shared_bank_cells", [])]
    shared_searches = [cell for model in result["models"].values() for task in model["tasks"].values()
                       for group in task["groups"] for cell in group.get("shared_search_cells", [])]
    adaptive_searches = [cell for model in result["models"].values() for task in model["tasks"].values()
                         for group in task["groups"] for cell in group.get("adaptive_search_cells", [])]
    result["request_cells"] = {"present": sum(cell["present"] for cell in bank_cells),
                               "completed": sum(cell["completed"] for cell in bank_cells),
                               "qualified": sum(cell["qualified"] for cell in bank_cells)}
    result["search_cells"] = {"present": sum(cell["present"] for cell in search_cells),
                              "completed": sum(cell["completed"] for cell in search_cells),
                              "qualified": sum(cell["qualified"] for cell in search_cells)}
    result["behavior_cells"] = {"completed": sum(cell["completed"] for cell in behaviors),
                                "qualified": sum(cell["qualified"] for cell in behaviors)}
    result["shared_request_cells"] = {"present": sum(cell["present"] for cell in shared_cells),
                                      "completed": sum(cell["completed"] for cell in shared_cells),
                                      "qualified": sum(cell["qualified"] for cell in shared_cells)}
    result["shared_search_cells"] = {"present": sum(cell["present"] for cell in shared_searches),
                                     "completed": sum(cell["completed"] for cell in shared_searches),
                                     "qualified": sum(cell["qualified"] for cell in shared_searches)}
    result["adaptive_search_cells"] = {"present": sum(cell["present"] for cell in adaptive_searches),
                                       "completed": sum(cell["completed"] for cell in adaptive_searches),
                                       "qualified": sum(cell["qualified"] for cell in adaptive_searches)}
    budget_cells = [cell for model in result["budget"]["models"].values() for task in model["tasks"].values()
                    for group in task["groups"] for cell in group["cells"]]
    budget_expected = sum(len(model["methods"]) * 2 * 8 for model in result["budget"]["models"].values())
    result["budget"].update(expected_cells=budget_expected, present_cells=sum(cell["present"] for cell in budget_cells),
                             finalized_cells=sum(cell["finalized"] for cell in budget_cells),
                             qualified_cells=sum(cell["qualified"] for cell in budget_cells))
    result["budget"]["complete"] = bool(budget_expected and len(budget_cells) == budget_expected
                                         and all(cell["present"] and cell["finalized"] for cell in budget_cells))
    result["budget"]["status"] = ("complete_attempts" if result["budget"]["complete"] else "incomplete"
                                    if result["budget"]["present_cells"] else "unqueried")
    result["missing_paths"] = sorted(auditor.missing)
    result["integrity_failures"] = auditor.failures
    result["identity_inventory"] = auditor.inventory
    result["verified_array_digest_links"] = sorted(auditor.array_digests_checked)
    result["verified_archival_relocations"] = auditor.relocated_arrays
    result["verified_preserved_source_uses"] = auditor.preserved_source_uses
    result["integrity_passed"] = bool(registration is not None and checkpoints and not auditor.failures)
    result["integrity_status"] = "unregistered" if registration is None else "verified" if result["integrity_passed"] else "failed_or_unverified"
    result["primary_grid_complete"] = (result["request_cells"]["completed"] == result["expected_request_cells"]
                                     and result["search_cells"]["completed"] == result["expected_search_cells"]
                                     and result["behavior_cells"]["completed"] == result["expected_behavior_cells"]
                                     and all(group["complete_marker"] for model in result["models"].values()
                                             for task in model["tasks"].values() for group in task["groups"]))
    result["shared_extension_complete"] = (result["shared_request_cells"]["completed"] == result["expected_shared_request_cells"]
                                            and result["shared_search_cells"]["completed"] == result["expected_shared_search_cells"])
    result["adaptive_extension_complete"] = result["adaptive_search_cells"]["completed"] == result["expected_adaptive_search_cells"]
    result["main_grid_complete"] = result["primary_grid_complete"] and result["shared_extension_complete"] and result["adaptive_extension_complete"]
    confirmation_present = result["request_cells"]["present"] + result["search_cells"]["present"]
    result["confirmation_status"] = ("unqueried" if not confirmation_present else
                                     "main_grid_complete" if result["main_grid_complete"] else "incomplete")
    result["study_complete"] = result["main_grid_complete"] and result["budget"]["complete"]
    result["registered_inference_available"] = result["integrity_passed"] and result["main_grid_complete"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("confirmation_status", "main_grid_complete", "study_complete",
                     "integrity_passed", "request_cells", "search_cells", "behavior_cells")}))


if __name__ == "__main__":
    main()

