"""Retry only two unexecuted dependency failures; preserve all completed controls.

No model/runtime import at module load. The default CLI validates and freezes
metadata. --execute belongs only to the root-owned isolated GPU worker.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import site
import sys

import numpy as np

from analyses import qualify_pythia_virtual_readout_v1 as base


ROOT, HOME = base.ROOT, base.HOME
RETRY_METHODS = ("materialized_page_zero_head", "virtual_page_zero_head")
BASE_SOURCE_SHA256 = "547bcaef2a5f9fbb176e92a4e9bee7807672cf4235fa16723417b438c64069b8"
PYWIN32_WHEEL_SHA256 = "b457f6d628a47e8a7346ce22acb7e1a46a4a78b52e1d17e1af56871bd19a93bc"
PYWIN32_RECEIPT = HOME / "virtual_readout_prototype_v1/pywin32_dependency_receipt_v1.json"


def link(path):
    return {"path": str(Path(path).relative_to(ROOT)), "sha256": base.digest(path)}


def pywin32_identity():
    receipt = base.read(PYWIN32_RECEIPT)
    wheel = receipt["wheel"]
    if (receipt["release"] != "312" or receipt["python_abi"] != "cp312-cp312-win_amd64"
            or wheel["sha256"] != PYWIN32_WHEEL_SHA256
            or base.digest(ROOT / wheel["path"]) != PYWIN32_WHEEL_SHA256):
        raise ValueError("The pinned official PyWin32 wheel identity changed.")
    target = Path(receipt["extraction"]["target"]).resolve()
    if not target.is_relative_to((ROOT / ".tmp").resolve()):
        raise ValueError("PyWin32 must remain in the separate optional-dependency cache.")
    for row in receipt["extraction"]["file_manifest"]:
        path = (ROOT / row["path"]).resolve()
        if not path.is_relative_to(target) or base.digest(path) != row["sha256"]:
            raise ValueError("An extracted pinned PyWin32 file changed.")
    if {path.name for path in target.glob("*.pth")} != {"pywin32.pth"}:
        raise ValueError("An unbound PyWin32 startup file appeared.")
    return {"distribution": "pywin32==312", "receipt": link(PYWIN32_RECEIPT),
            "wheel": {name: wheel[name] for name in ("path", "url", "sha256", "actual_bytes")},
            "target": str(target), "bootstrap_source_sha256": receipt["bootstrap_source_sha256"],
            "postinstall_executed": False, "registry_changes": False, "installed_into_environment": False}


def validate_parent_record(method, record, arrays, expected, states, labels):
    """Validate actual completed results and strictly identify the two retry cases."""
    if record.get("method") != method or record.get("reference_capture_calls") != 0 or record.get("new_full_model_forward_calls") != 0:
        raise ValueError("The parent method identity or execution counts differ.")
    for name, value in (("reference_logits", expected), ("normalized_states", states), ("labels", np.asarray(labels))):
        if not np.array_equal(arrays.get(name), value):
            raise ValueError("The parent raw evidence differs from the saved state/reference cohort.")
    actual = arrays.get("requested_logits")
    if method in RETRY_METHODS:
        failures = record.get("errors", [])
        eligible = (record.get("completed") is False and record.get("qualified") is False
                    and record.get("primitive_projection_call_attempts") == 0
                    and record.get("original_control_projection_calls") == 0
                    and record.get("external_vmm_ledger") is None
                    and isinstance(actual, np.ndarray) and actual.shape == (0, 2)
                    and len(failures) == 1 and failures[0].get("type") == "ModuleNotFoundError"
                    and failures[0].get("stage") == "setup_or_execution"
                    and failures[0].get("message") == "No module named 'win32api'")
        if not eligible:
            raise ValueError("Only the original zero-projection win32api failures may be retried.")
        return {"method": method, "action": "retry_dependency_only", "original_qualified": False,
                "original_projection_attempts": 0}
    if (record.get("completed") is not True or record.get("errors")
            or record.get("primitive_projection_call_attempts") != 1
            or record.get("original_control_projection_calls") != int(method == "original_full_head")
            or not isinstance(actual, np.ndarray) or actual.shape != expected.shape
            or actual.dtype != expected.dtype or not np.isfinite(actual).all()):
        raise ValueError("A parent completed control is incomplete or has invalid raw evidence.")
    comparison = base.qualification_vectors(actual[:, 0] - actual[:, 1], expected[:, 0] - expected[:, 1], actual, expected)
    saved = record.get("comparison", {})
    for name, value in comparison.items():
        other = saved.get(name)
        equal = other == value if isinstance(value, (bool, type(None))) else isinstance(other, (int, float)) and np.isclose(other, value, rtol=1e-10, atol=1e-12)
        if not equal:
            raise ValueError("A parent numerical summary disagrees with its original raw outputs.")
    exact = bool(np.array_equal(np.ascontiguousarray(actual).view(np.uint32), np.ascontiguousarray(expected).view(np.uint32)))
    qualified = bool(comparison["contract_passed"] and record.get("state_restored")
                     and record.get("temporary_restoration_passed")
                     and (record.get("external_vmm_ledger") is None or record["external_vmm_ledger"]["closed"]))
    if record.get("qualified") != qualified or record.get("requested_logits_exact_fp32") != exact:
        raise ValueError("A parent outcome flag disagrees with unchanged numerical/resource checks.")
    return {"method": method, "action": "reuse_completed_without_projection",
            "original_qualified": qualified, "original_projection_attempts": 1,
            "comparison": comparison, "exact_fp32": exact}


def parent_inputs(key):
    if base.digest(Path(base.__file__)) != BASE_SOURCE_SHA256:
        raise ValueError("The original seven-arm producer source changed; do not rerun or reinterpret it.")
    states, logits, labels, token_rows, provenance = base.completed_inputs(key)
    expected = logits[:, list(labels)].copy()
    directory = base.OUTPUT / key / "trial_v3"
    protocol_path = directory / "protocol.json"
    protocol = base.read(protocol_path)
    for name, checksum in protocol["sources"].items():
        if base.digest(ROOT / name) != checksum:
            raise ValueError("A producer source bound to the original trial changed.")
    if protocol["model"] != key or protocol["provenance"] != provenance:
        raise ValueError("The parent trial belongs to another checkpoint or saved input cohort.")
    records, audit = {}, {}
    for method in base.METHODS:
        path = directory / (method + ".json")
        record = base.read(path)
        if record["protocol_sha256"] != base.digest(protocol_path) or record.get("checkpoint_sha256") != provenance["checkpoint_sha256"]:
            raise ValueError("A parent control differs from its immutable protocol.")
        arrays_path = (directory / record["arrays"]).resolve()
        if arrays_path != (directory / (method + ".npz")).resolve():
            raise ValueError("A parent control points to unexpected raw-array storage.")
        if base.digest(arrays_path) != record["arrays_sha256"]:
            raise ValueError("A parent control's immutable raw arrays changed.")
        with np.load(arrays_path, allow_pickle=False) as saved:
            arrays = {name: saved[name].copy() for name in saved.files}
        audit[method] = {**validate_parent_record(method, record, arrays, expected, states, labels),
                         "record": link(path), "arrays": link(arrays_path)}
        records[method] = record
    return states, expected, labels, token_rows, provenance, records, audit, protocol_path


def freeze(key, output):
    output = Path(output).resolve()
    if not output.is_relative_to(base.OUTPUT.resolve()):
        raise ValueError("Keep the continuation in its separate readout output tree.")
    data = parent_inputs(key)
    _, _, labels, token_rows, provenance, _, audit, parent_protocol = data
    dependency = {"cuda_python": base.dependency_identity(), "pywin32": pywin32_identity()}
    value = {"schema": "pythia_virtual_readout_dependency_continuation_protocol_v1", "model": key,
             "sources": {"analyses/continue_pythia_virtual_readout_v1.py": base.digest(__file__),
                         "tests/test_pythia_virtual_readout_continuation_cpu_v1.py": base.digest(ROOT / "tests/test_pythia_virtual_readout_continuation_cpu_v1.py")},
             "unchanged_producer_source_sha256": BASE_SOURCE_SHA256, "parent_protocol": link(parent_protocol),
             "parent_controls": audit, "retry_methods": RETRY_METHODS,
             "reused_actual_controls": [method for method in base.METHODS if method not in RETRY_METHODS],
             "labels": labels, "token_rows": token_rows, "provenance": provenance,
             "dependencies": dependency,
             "bootstrap": "Isolated worker only: verified site.addsitedir and scoped DLL directories; no pip/postinstall/registry/global environment changes",
             "unchanged_execution": "Call original base.arm exactly once for each of the two zero-projection win32api failures; preserve every actual parent control and its outcome",
             "new_reference_capture_calls": 0, "new_original_control_projection_calls": 0,
             "new_full_model_forward_calls": 0, "numerical_contract_changed": False,
             "environment_scope": "Original checkpoint, native implementation, Torch/Transformers versions and GPU name must match the saved parent capture",
             "scope": "Dependency-repair primitive qualification only; old and new attempt clocks are not a matched performance comparison"}
    path = output / "protocol.json"
    if path.exists():
        previous = base.read(path)
        previous.pop("created_utc", None)
        if previous != json.loads(json.dumps(value)):
            raise ValueError("Preserve the old continuation source/dependency frame and choose a new trial.")
    else:
        base.save(path, {**value, "created_utc": datetime.now(timezone.utc).isoformat()})
    return data, dependency, path


def validate_runtime_environment(environment, provenance):
    original = provenance["source_environment"]
    for name in ("checkpoint_sha256", "repository", "revision", "torch", "transformers",
                 "native_implementation_sha256", "gpu"):
        if environment.get(name) != original.get(name):
            raise ValueError("The dependency continuation changed the original runtime frame: " + name)


@contextmanager
def scoped_worker_bootstrap(dependency, *, add_site=None, add_dll=None, path_list=None):
    """Process-local paths/DLL handles only; package/DLL imports die with worker.

    Dependency contents are verified before this function. Provided PyWin32 .pth
    imports only its inspected portable bootstrap, never its postinstall script.
    Injected callbacks support CPU tests without importing package binaries.
    """
    add_site = add_site or site.addsitedir
    add_dll = add_dll or os.add_dll_directory
    paths = sys.path if path_list is None else path_list
    previous = list(paths)
    handles = []
    cuda_root = Path(dependency["cuda_python"]["target"])
    pywin_root = Path(dependency["pywin32"]["target"])
    if list(cuda_root.glob("*.pth")) or {path.name for path in pywin_root.glob("*.pth")} != {"pywin32.pth"}:
        raise ValueError("An unbound dependency startup file appeared.")
    directories = [pywin_root / "pywin32_system32", pywin_root / "win32", pywin_root / "pythonwin", cuda_root / "cuda"]
    try:
        for directory in directories:
            if directory.is_dir():
                handles.append(add_dll(str(directory)))
        add_site(str(cuda_root))
        add_site(str(pywin_root))
        yield {"site_roots": [str(cuda_root), str(pywin_root)], "dll_directories": [str(path) for path in directories if path.is_dir()],
               "postinstall_calls": 0, "registry_calls": 0,
               "lifetime": "Process-local paths restored and owned DLL-directory handles closed; loaded package modules/DLLs are confined to the isolated worker process"}
    finally:
        paths[:] = previous
        for handle in reversed(handles):
            handle.close()


def execute(key, output):
    data, dependency, receipt = freeze(key, output)
    states, expected, labels, token_rows, provenance, parents, audit, _ = data
    new = {}
    with scoped_worker_bootstrap(dependency) as bootstrap:
        if metadata.version("cuda-python") != "12.4.0" or metadata.version("pywin32") != "312":
            raise RuntimeError("The isolated worker did not resolve the exact cached dependency versions.")
        import torch
        from experiments.pythia_compiler_study.model import load_model

        model, tokenizer, environment = load_model(key)
        del tokenizer
        validate_runtime_environment(environment, provenance)
        with torch.inference_mode():
            packet = torch.zeros((1, token_rows, base.WIDTHS[key]), dtype=torch.float32, device="cuda")
            packet[0, :len(states)] = torch.from_numpy(states).to(device="cuda")
        for method in RETRY_METHODS:
            path = output / (method + ".json")
            if path.exists():
                value = base.read(path)
                if value["continuation_protocol_sha256"] != base.digest(receipt) or base.digest(output / value["arrays"]) != value["arrays_sha256"]:
                    raise ValueError("A completed continuation attempt changed.")
                new[method] = value
                continue
            # The source and numerical gate are the immutable original function.
            result, values = base.arm(model, packet, labels, method, expected)
            arrays_path = output / (method + ".npz")
            np.savez_compressed(arrays_path, requested_logits=values if values is not None else np.empty((0, 2), np.float32),
                                reference_logits=expected, normalized_states=states, labels=np.asarray(labels))
            value = {**result, "continuation_protocol_sha256": base.digest(receipt),
                     "parent_dependency_failure": audit[method]["record"],
                     "arrays": arrays_path.name, "arrays_sha256": base.digest(arrays_path),
                     "checkpoint_sha256": environment["checkpoint_sha256"]}
            base.save(path, value)
            new[method] = value
            if result["external_vmm_ledger"] is not None and not result["external_vmm_ledger"]["closed"]:
                raise RuntimeError("A VMM resource remains live; stop this isolated continuation worker.")
    combined = {method: new[method] if method in new else parents[method] for method in base.METHODS}
    summary = {"schema": "pythia_virtual_readout_dependency_continuation_summary_v1", "model": key,
               "protocol_sha256": base.digest(receipt), "bootstrap": bootstrap,
               "primitive_gate_passed": all(combined[method]["qualified"] for method in base.REQUIRED_VMM_METHODS),
               "methods": {method: {"qualified": value["qualified"], "source": "dependency_retry" if method in new else "unchanged_parent_actual_control",
                                      "record": link(output / (method + ".json")) if method in new else audit[method]["record"]}
                           for method, value in combined.items()},
               "new_reference_capture_calls": sum(row["reference_capture_calls"] for row in new.values()),
               "new_original_control_projection_calls": sum(row["original_control_projection_calls"] for row in new.values()),
               "new_primitive_projection_attempts": sum(row["primitive_projection_call_attempts"] for row in new.values()),
               "new_full_model_forward_calls": sum(row["new_full_model_forward_calls"] for row in new.values()),
               "parent_actual_control_projections_repeated": False,
               "scope": "Only dependency-failed arms continued; all five actual original controls and failures remain unchanged. No matched timing comparison or speed claim."}
    base.save(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(base.WIDTHS), required=True)
    parser.add_argument("--trial", default="trial_v4_pywin32_312")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    output = base.OUTPUT / args.model / args.trial
    if args.execute:
        value = execute(args.model, output)
    else:
        _, _, path = freeze(args.model, output)
        value = {"status": "continuation_metadata_frozen_only", "protocol": link(path),
                 "package_runtime_or_gpu_probe_executed": False}
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
