"""Prospective seven-control readout gate using completed native state captures.

Default execution freezes source/data metadata only. --execute is reserved for
the coordinated GPU worker. No full model forward or reference recapture occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
from importlib import metadata
import json
from pathlib import Path
import time

import numpy as np

from analyses.audit_pythia_local_study_v1 import qualification_vectors, RESTORATION_ALLOWANCE
from routing_aware_atos.pythia_virtual_readout_v1 import plan_pages, padded_placement


ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "artifacts/pythia_compiler_study_v1/local_study_v1"
PROBES = ROOT / "artifacts/pythia_compiler_study_v1/fixed_shape_packing_probe_v1"
OUTPUT = ROOT / "outputs/pythia_virtual_readout_v1"
WIDTHS = {"70m": 512, "160m": 768, "410m": 1024}
PADDED_WIDTHS = (128, 1024, 4096)
PADDED_METHODS = {"padded_" + str(width) + "_head": width for width in PADDED_WIDTHS}
METHODS = ("original_full_head", "materialized_page_zero_head", "direct_two_row_head",
           *PADDED_METHODS, "virtual_page_zero_head")
REQUIRED_VMM_METHODS = ("original_full_head", "materialized_page_zero_head", "virtual_page_zero_head")
DEPENDENCY_RECEIPT = HOME / "virtual_readout_prototype_v1/optional_dependency_receipt_v1.json"
WHEEL_SHA256 = "07db8b89ac34ba4520b070f8de971f0266229fabe2443608ca91a8b93d572c09"
SOURCES = ("analyses/qualify_pythia_virtual_readout_v1.py",
           "src/routing_aware_atos/pythia_virtual_readout_v1.py",
           "tests/test_pythia_virtual_readout_cpu_v1.py",
           "experiments/pythia_compiler_study/model.py",
           "analyses/audit_pythia_local_study_v1.py")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def dependency_identity():
    receipt = read(DEPENDENCY_RECEIPT)
    wheel = receipt["wheel"]
    if (receipt["release"] != "12.4.0" or receipt["python_abi"] != "cp312-cp312-win_amd64"
            or wheel["sha256"] != WHEEL_SHA256 or digest(ROOT / wheel["path"]) != WHEEL_SHA256):
        raise ValueError("The cached official CUDA Python dependency identity changed.")
    target = Path(receipt["extraction"]["target"]).resolve()
    if not target.is_relative_to((ROOT / ".tmp").resolve()):
        raise ValueError("The optional dependency target escaped its separate cache.")
    for row in receipt["extraction"]["file_manifest"]:
        path = (ROOT / row["path"]).resolve()
        if not path.is_relative_to(target) or digest(path) != row["sha256"]:
            raise ValueError("An extracted official dependency file changed.")
    return {"distribution": "cuda-python==12.4.0", "binding": "cuda.cuda",
            "receipt": {"path": str(DEPENDENCY_RECEIPT.relative_to(ROOT)), "sha256": digest(DEPENDENCY_RECEIPT)},
            "wheel": {name: wheel[name] for name in ("path", "url", "sha256", "actual_bytes")},
            "target": str(target), "installed_into_primary_environment": False,
            "package_import_or_driver_operation_performed_by_this_check": False}


def completed_inputs(key):
    """Reuse saved normalized states and full original native-head outputs."""
    report_path = PROBES / key / "development/report.json"
    report = read(report_path)
    arrays_path = ROOT / report["arrays"]
    if not arrays_path.is_file():
        arrays_path = report_path.parent / Path(str(report["arrays"]).replace("\\", "/")).name
    if digest(arrays_path) != report["arrays_sha256"]:
        raise ValueError("The completed state/readout probe changed.")
    checkpoint_path = ROOT / "artifacts/pythia_compiler_study_v1" / (key + "_checkpoint_cache_v1.json")
    checkpoint = read(checkpoint_path)
    weight = next(row for row in checkpoint["files"] if row["file"] == "model.safetensors")
    if (report["environment"]["repository"] != checkpoint["repository"]
            or report["environment"]["revision"] != checkpoint["revision"]
            or report["environment"]["checkpoint_sha256"] != weight["sha256"]):
        raise ValueError("The saved readout states belong to another pinned checkpoint.")
    source = ROOT / report["source_qualification_arrays"]
    if digest(source) != report["source_qualification_sha256"]:
        raise ValueError("The original qualification-array provenance changed.")
    if digest(HOME / "inputs.json") != report["inputs_sha256"]:
        raise ValueError("The probe input cohort changed.")
    with np.load(arrays_path, allow_pickle=False) as arrays:
        states = arrays["original_normalized_final_states"].copy()
        logits = arrays["original_native_logits"].copy()
        saved = arrays["saved_reference_logits"]
        if states.shape != (14, WIDTHS[key]) or states.dtype != np.float32 or logits.shape != (14, 50304) or logits.dtype != np.float32:
            raise ValueError("The bounded existing 14-state native capture has another shape or dtype.")
        if not np.array_equal(logits.view(np.uint32), saved.view(np.uint32)):
            raise ValueError("The completed native logits disagree with their independent original reference.")
    if not np.isfinite(states).all() or not np.isfinite(logits).all():
        raise ValueError("The completed readout evidence contains nonfinite values.")
    labels = tuple(report["labels"])
    token_rows = len(report["input_ids"])
    if token_rows < len(states):
        raise ValueError("This initial gate requires the existing 14 states to fit one original-T packet.")
    plan_pages(50304, WIDTHS[key], labels, 65536)
    return states, logits, labels, token_rows, {
        "report": {"path": str(report_path.relative_to(ROOT)), "sha256": digest(report_path)},
        "arrays": {"path": str(arrays_path.relative_to(ROOT)), "sha256": digest(arrays_path)},
        "original_qualification": {"path": str(source.relative_to(ROOT)), "sha256": digest(source)},
        "checkpoint_receipt": {"path": str(checkpoint_path.relative_to(ROOT)), "sha256": digest(checkpoint_path)},
        "checkpoint_sha256": weight["sha256"], "revision": checkpoint["revision"],
        "context_identity": report["context_identity"], "source_environment": report["environment"]}


def freeze(key, output):
    output = Path(output).resolve()
    if not output.is_relative_to(OUTPUT.resolve()):
        raise ValueError("Primitive trial files must remain in their separate output directory.")
    states, logits, labels, token_rows, provenance = completed_inputs(key)
    body = {"schema": "pythia_virtual_readout_primitive_protocol_v3", "model": key,
            "sources": {name: digest(ROOT / name) for name in SOURCES}, "provenance": provenance,
            "optional_dependency": dependency_identity(),
            "state_rows": len(states), "token_rows": token_rows, "width": WIDTHS[key],
            "vocabulary": 50304, "labels": labels, "methods": METHODS,
            "padded_dense_controls": {method: padded_placement(labels, width) for method, width in PADDED_METHODS.items()},
            "padded_control_policy": "All three widths retained; collide at original-label modulo width => unsupported with zero projection calls; never shift slots",
            "required_vmm_gate_methods": REQUIRED_VMM_METHODS,
            "maximum_virtual_bytes": 512 * 1024**2, "maximum_physical_bytes": 16 * 1024**2,
            "maximum_mapping_pages": 8192,
            "weight_policy": "Original untouched; complete private live pages copied, inactive pages zero; materialized control has identical contents",
            "query": "Two raw logits and their contrast only; no full-vocabulary or argmax replacement",
            "contract": "Frozen qualification_vectors helper: original 1e-4 absolute contrast and scaled vector tolerances with equal requested-pair winner; exact FP32 bits reported separately",
            "direct_and_padded_control_policy": "Always retain each declared outcome; eligible individually whenever supported and the same numerical/resource contract passes, without an extra bitwise gate",
            "clock": "Resident original weights and one common uploaded saved-state packet; each arm charges fresh specialization setup, native linear operation, requested-output delivery and complete cleanup",
            "research_scope": "Single primitive gate per existing 14-state IOI context and model; no latency advantage, model-forward, new prompt or scientific-usefulness claim",
            "graph_scope": "No captured graph in this primitive gate; prototype graph leases must be reset before close",
            "references_reused": True, "reference_capture_calls": 0,
            "planned_original_control_projection_calls": 1, "full_model_forward_calls": 0,
            "prior_art": ["CUDA virtual aliasing", "Shared immutable zero pages", "vTensor/vAttention", "BlockLock fixed numerical geometry"],
            "primary_study_modified": False}
    path = output / "protocol.json"
    if path.exists():
        old = read(path)
        old.pop("created_utc", None)
        if old != json.loads(json.dumps(body)):
            raise ValueError("Preserve the old primitive source/data frame and choose another trial.")
    else:
        save(path, {**body, "created_utc": datetime.now(timezone.utc).isoformat()})
    return states, logits, labels, token_rows, provenance, path


def arm(model, packet, labels, method, expected):
    preflight_started = time.perf_counter()
    if method not in METHODS:
        raise ValueError("Unknown readout primitive control.")
    placement = padded_placement(labels, PADDED_METHODS[method], model.config.vocab_size) if method in PADDED_METHODS else None
    if placement is not None and not placement["supported"]:
        # No Torch import, device allocation, or projection precedes this decision.
        return {"method": method, "completed": True, "qualified": False, "errors": [],
                "placement_supported": False, "placement": placement,
                "output_width": placement["output_width"], "wanted_slots": placement["wanted_slots"],
                "unsupported_reason": placement["unsupported_reason"],
                "comparison": None, "requested_logits_exact_fp32": False,
                "reference_capture_calls": 0, "original_control_projection_calls": 0,
                "primitive_projection_call_attempts": 0, "new_full_model_forward_calls": 0,
                "state_restored": True, "temporary_restoration_passed": True,
                "before_allocated_bytes": None, "after_allocated_bytes": None,
                "peak_allocated_bytes": None, "external_vmm_ledger": None,
                "seconds": time.perf_counter() - preflight_started,
                "setup_seconds": None, "execution_and_delivery_seconds": None, "cleanup_seconds": None,
                "scope": "Unsupported modulo placement decided on CPU before any projection or device operation."}, None
    import torch
    from experiments.pythia_compiler_study.cuda_reference import model_identity
    from routing_aware_atos.pythia_virtual_readout_v1 import OfficialCudaDriver, ShadowHead

    original = model.embed_out.weight
    signature = model_identity(model)
    pointer, version = original.data_ptr(), original._version
    if model.embed_out.bias is not None or original.stride() != (original.shape[1], 1):
        raise ValueError("The primitive requires the original bias-free contiguous native head.")
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    started = preflight_started
    shadow = matrix = output = requested = None
    values, errors, ledger = None, [], None
    original_control_calls = primitive_calls = 0
    prepared = evaluated = None
    try:
        with torch.inference_mode():
            if method == "original_full_head":
                matrix = original
            elif method == "direct_two_row_head":
                matrix = original[list(labels)].contiguous()
            elif placement is not None:
                matrix = torch.zeros((placement["output_width"], original.shape[1]),
                                     device=original.device, dtype=original.dtype)
                matrix[list(placement["wanted_slots"])] = original[list(labels)]
            else:
                driver = OfficialCudaDriver(device=original.device.index)
                if method == "materialized_page_zero_head":
                    granularity = driver.granularity()
                    plan = plan_pages(original.shape[0], original.shape[1], labels, granularity)
                    matrix = torch.zeros_like(original)
                    for _, offset, count in plan.private_copies:
                        matrix.reshape(-1)[offset // 4:(offset + count) // 4].copy_(original.reshape(-1)[offset // 4:(offset + count) // 4])
                elif method == "virtual_page_zero_head":
                    shadow = ShadowHead(driver, pointer, original.shape[0], original.shape[1], labels, original_owner=original)
                    matrix = shadow.torch_weight()
                else:
                    raise ValueError("Unknown readout primitive control.")
            torch.cuda.synchronize()
            prepared = time.perf_counter()
            primitive_calls += 1
            if method == "original_full_head":
                original_control_calls += 1
                output = model.embed_out(packet)
            else:
                output = torch.nn.functional.linear(packet, matrix)
            if method == "direct_two_row_head":
                requested = output[0, :len(expected)]
            else:
                requested = output[0, :len(expected), list(placement["wanted_slots"] if placement is not None else labels)]
            values = requested.cpu().numpy().copy()
            torch.cuda.synchronize()
            evaluated = time.perf_counter()
    except Exception as error:
        errors.append({"stage": "setup_or_execution", "type": type(error).__name__, "message": str(error)})
        if hasattr(error, "owner"):
            shadow = error.owner
    finally:
        output = requested = matrix = None
        gc.collect()
        if shadow is not None:
            try:
                shadow.close()
            except Exception as error:
                errors.append({"stage": "vmm_cleanup", "type": type(error).__name__, "message": str(error)})
            ledger = shadow.ledger()
        torch.cuda.synchronize()
    ended = time.perf_counter()
    after = torch.cuda.memory_allocated()
    restored = model_identity(model) == signature and original.data_ptr() == pointer and original._version == version
    temporary = after <= before + RESTORATION_ALLOWANCE
    if values is not None:
        actual_contrast = values[:, 0] - values[:, 1]
        native_contrast = expected[:, 0] - expected[:, 1]
        comparison = qualification_vectors(actual_contrast, native_contrast, values, expected)
        exact = bool(np.array_equal(values.view(np.uint32), expected.view(np.uint32)))
    else:
        comparison, exact = None, False
    closed = ledger is None or ledger["closed"]
    record = {"method": method, "completed": not errors, "errors": errors,
              "placement_supported": True, "placement": placement,
              "output_width": placement["output_width"] if placement is not None else 2 if method == "direct_two_row_head" else original.shape[0],
              "wanted_slots": placement["wanted_slots"] if placement is not None else (0, 1) if method == "direct_two_row_head" else labels,
              "comparison": comparison, "requested_logits_exact_fp32": exact,
              "qualified": bool(not errors and comparison and comparison["contract_passed"] and restored and temporary and closed),
              "state_restored": restored, "temporary_restoration_passed": temporary,
              "before_allocated_bytes": before, "after_allocated_bytes": after,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "external_vmm_ledger": ledger,
              "seconds": ended - started, "setup_seconds": prepared - started if prepared else None,
              "execution_and_delivery_seconds": evaluated - prepared if evaluated else None,
              "cleanup_seconds": ended - evaluated if evaluated else None,
              "reference_capture_calls": 0,
              "original_control_projection_calls": original_control_calls,
              "primitive_projection_call_attempts": primitive_calls,
              "new_full_model_forward_calls": 0,
              "scope": "Requested logits only. GPU qualification call durations are not a registered performance comparison."}
    return record, values


def execute(key, output):
    states, logits, labels, token_rows, provenance, receipt = freeze(key, output)
    if metadata.version("cuda-python") != "12.4.0":
        raise RuntimeError("Install the prospectively declared optional cuda-python==12.4.0 before this gate.")
    import torch
    from experiments.pythia_compiler_study.model import load_model

    model, tokenizer, environment = load_model(key)
    del tokenizer
    if environment["checkpoint_sha256"] != provenance["checkpoint_sha256"]:
        raise ValueError("The resident model differs from the completed state capture.")
    with torch.inference_mode():
        packet = torch.zeros((1, token_rows, WIDTHS[key]), device="cuda", dtype=torch.float32)
        packet[0, :len(states)] = torch.from_numpy(states).to(device="cuda")
    expected = logits[:, list(labels)].copy()
    results = []
    for method in METHODS:
        path = output / (method + ".json")
        if path.exists():
            value = read(path)
            if value["protocol_sha256"] != digest(receipt) or digest(output / value["arrays"]) != value["arrays_sha256"]:
                raise ValueError("A completed primitive gate record changed.")
            results.append(value)
            continue
        record, values = arm(model, packet, labels, method, expected)
        arrays_path = output / (method + ".npz")
        np.savez_compressed(arrays_path, requested_logits=values if values is not None else np.empty((0, 2), np.float32),
                            reference_logits=expected, normalized_states=states, labels=np.asarray(labels))
        value = {**record, "protocol_sha256": digest(receipt), "arrays": arrays_path.name,
                 "arrays_sha256": digest(arrays_path), "checkpoint_sha256": environment["checkpoint_sha256"]}
        save(path, value)
        results.append(value)
        if record["external_vmm_ledger"] is not None and not record["external_vmm_ledger"]["closed"]:
            raise RuntimeError("An external VMM resource remained live; stop this isolated worker.")
    required = [row for row in results if row["method"] in REQUIRED_VMM_METHODS]
    summary = {"schema": "pythia_virtual_readout_primitive_summary_v3", "model": key,
               "protocol_sha256": digest(receipt), "environment": environment,
               "primitive_gate_passed": all(row["qualified"] for row in required),
               "direct_two_row_control_qualified": next(row["qualified"] for row in results if row["method"] == "direct_two_row_head"),
               "padded_dense_control_admission": {row["method"]: {"supported": row["placement_supported"], "qualified": row["qualified"], "placement": row["placement"]} for row in results if row["method"] in PADDED_METHODS},
               "methods": [{name: row[name] for name in ("method", "qualified", "seconds", "requested_logits_exact_fp32",
                                                            "placement_supported", "output_width", "wanted_slots",
                                                            "primitive_projection_call_attempts", "original_control_projection_calls")} for row in results],
               "reference_capture_calls": 0,
               "original_control_projection_calls": sum(row["original_control_projection_calls"] for row in results),
               "primitive_projection_call_attempts": sum(row["primitive_projection_call_attempts"] for row in results),
               "new_full_model_forward_calls": 0,
               "reference_reuse_scope": "Saved normalized states and original expected scores are reused; the original full-head control projection is newly executed and separately counted.",
               "scope": "Primitive numerical/resource gate only; no novelty, speedup or behavioral result"}
    save(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(WIDTHS), required=True)
    parser.add_argument("--trial", default="trial_v3")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    output = OUTPUT / args.model / args.trial
    if args.execute:
        result = execute(args.model, output)
    else:
        _, _, _, _, _, path = freeze(args.model, output)
        result = {"status": "source_and_saved_inputs_frozen_only", "protocol": str(path.relative_to(ROOT)),
                  "model_libraries_imported": False, "new_driver_operations": 0}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
