"""Complete request clocks and saved observations for the local Pythia study."""
from datetime import datetime, timezone
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from routing_aware_atos import pythia_compiler_v1 as compiler
from .inputs import ROOT, HOME, digest


OUT = ROOT / "outputs/pythia_compiler_study_v1"
TOLERANCE = 1e-4
RESTORATION_ALLOWANCE = 16 * 1024**2
MODES = (*compiler.MODES, "cached_compiled", "shared", "canonical_cached", "canonical_shared")
EXTENSION_MODES = ("packed_cached", "packed_shared", "packed_unpacked", "packed_readout", "packed_mlp",
                   "native_graph", "native_graph_packed", "canonical_cached_transport", "canonical_shared_transport",
                   "packed_graph_cached", "packed_graph_shared", "packed_graph_unpacked",
                   "packed_graph_readout", "packed_graph_mlp")


def prepare_context(model, record, mode):
    adapter = None
    if mode.startswith("packed_") or mode.endswith("_transport"):
        from .cuda_reference import NativeMaskScalarAdapter
        adapter = NativeMaskScalarAdapter(model)
        adapter.__enter__()
    try:
        context = compiler.prepare(model, record["input_ids"], record["donor_input_ids"], record["labels"])
    except BaseException:
        if adapter is not None:
            adapter.close()
        raise
    if adapter is not None:
        context.native_adapter = adapter
    if mode.startswith("packed_graph_"):
        from routing_aware_atos.pythia_graph_operators_v1 import GraphOperatorEngine
        try:
            context.operator_engine = GraphOperatorEngine(context, warmup=1, isolated_worker=True)
        except BaseException:
            close_context(context)
            raise
    if mode in ("native_graph", "native_graph_packed"):
        from .cuda_reference import NativeCudaReference
        context.native_executor = NativeCudaReference(model, record, prepared=context, warmup=1,
                                                       pack_readout=mode == "native_graph_packed",
                                                       isolated_worker=True)
    return context


def close_context(context):
    details = {}
    if context is not None and hasattr(context, "operator_engine"):
        details["operator_engine"] = context.operator_engine.close()
        del context.operator_engine
    if context is not None and hasattr(context, "native_executor"):
        details["native_executor"] = context.native_executor.close()
        del context.native_executor
    if context is not None and hasattr(context, "native_adapter"):
        details["native_adapter"] = context.native_adapter.close()
        del context.native_adapter
    return details


def evaluate(context, masks, mode="compiled", batch=16, **kwargs):
    if mode in ("canonical_cached_transport", "canonical_shared_transport"):
        from .cuda_reference import NativeMaskScalarAdapter
        with nullcontext() if hasattr(context, "native_adapter") else NativeMaskScalarAdapter(context.model):
            result = evaluate(context, masks, mode=mode.removesuffix("_transport"), batch=batch, **kwargs)
        result["mode"] = mode
        return result
    if mode in ("native_graph", "native_graph_packed"):
        if not hasattr(context, "native_executor"):
            raise ValueError("A graph backend requires an explicitly prepared, owned native context.")
        result = context.native_executor.evaluate(masks, **kwargs)
        # The prepared Context already owns the clean reference. Keep optional
        # candidate logits only when the caller explicitly requests them.
        result.pop("full_logits", None)
        return result
    if mode.startswith("packed_"):
        from routing_aware_atos.pythia_packed_compiler_v1 import evaluate_packed
        from .cuda_reference import NativeMaskScalarAdapter
        if mode not in EXTENSION_MODES:
            raise ValueError("Unknown native packing profile.")
        flags = mode.replace("packed_graph_", "packed_")
        engine = getattr(context, "operator_engine", None)
        if mode.startswith("packed_graph_") and engine is None:
            raise ValueError("A graph packing profile requires an explicitly owned operator engine.")
        engine_options = {"operator_engine": engine} if engine is not None else {}
        with nullcontext() if hasattr(context, "native_adapter") else NativeMaskScalarAdapter(context.model):
            result = evaluate_packed(context, masks, batch=batch, sharing=flags != "packed_cached",
                                     pack_mlp=flags not in ("packed_unpacked", "packed_readout"),
                                     pack_readout=flags not in ("packed_unpacked", "packed_mlp"),
                                     **engine_options, **kwargs)
        result["implementation_mode"] = result["mode"]
        result["mode"] = mode
        return result
    if mode in ("canonical_cached", "canonical_shared"):
        from routing_aware_atos.pythia_canonical_compiler_v1 import evaluate_canonical
        result = evaluate_canonical(context, masks, batch=batch, sharing=mode == "canonical_shared", **kwargs)
        result["implementation_mode"] = result["mode"]
        result["mode"] = mode
        return result
    if mode in ("cached_compiled", "shared"):
        from routing_aware_atos.pythia_shared_compiler_v1 import evaluate_shared
        result = evaluate_shared(context, masks, batch=batch, sharing=mode == "shared", **kwargs)
        result["implementation_mode"] = result["mode"]
        result["mode"] = mode
        return result
    return compiler.evaluate(context, masks, mode=mode, batch=batch, **kwargs)


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, **{key: np.asarray(value) for key, value in arrays.items()})
    partial.replace(path)


def state_identity(model):
    return (tuple((name, id(parameter), parameter._version, str(parameter.device), str(parameter.dtype))
                  for name, parameter in model.named_parameters()),
            tuple((id(module), tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
                  for module in model.modules()),
            tuple((id(layer.attention), "_attn" in layer.attention.__dict__,
                   id(layer.attention.__dict__.get("_attn")) if "_attn" in layer.attention.__dict__
                   else id(type(layer.attention)._attn)) for layer in model.gpt_neox.layers))


def errors(actual, reference):
    actual, reference = np.asarray(actual, float), np.asarray(reference, float)
    if actual.shape != reference.shape:
        raise ValueError("Output and reference shapes differ.")
    finite = bool(np.isfinite(actual).all() and np.isfinite(reference).all())
    if not finite:
        return {"finite": False, "absolute": None, "scaled_infinity": None,
                "scaled_l2": None, "passed": False}
    delta = actual - reference
    absolute = float(np.max(np.abs(delta)))
    scaled_infinity = absolute / max(1.0, float(np.max(np.abs(reference))))
    scaled_l2 = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(reference)))
    return {"finite": finite, "absolute": absolute, "scaled_infinity": scaled_infinity,
            "scaled_l2": scaled_l2,
            "passed": finite and absolute <= TOLERANCE and scaled_infinity <= TOLERANCE and scaled_l2 <= TOLERANCE}


def request(model, record, masks, mode, batch):
    before_state = state_identity(model)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    context = None
    try:
        context = prepare_context(model, record, mode)
        torch.cuda.synchronize()
        prepared = time.perf_counter()
        result = evaluate(context, masks, mode=mode, batch=batch)
        a, b = record["labels"]
        clean_contrast = float((context.clean_logits[0, a] - context.clean_logits[0, b]).cpu())
        torch.cuda.synchronize()
        evaluated = time.perf_counter()
    finally:
        backend_cleanup = close_context(context)
        del context
        torch.cuda.synchronize()
        if torch.cuda.memory_allocated() > before + RESTORATION_ALLOWANCE:
            gc.collect()
            torch.cuda.synchronize()
    ended = time.perf_counter()
    after = torch.cuda.memory_allocated()
    result.update(seconds=ended - started, preparation_seconds=prepared - started,
                  evaluation_seconds=evaluated - prepared, cleanup_seconds=ended - evaluated,
                  clean_contrast=clean_contrast, before_allocated_bytes=before,
                  backend_cleanup=backend_cleanup,
                  after_allocated_bytes=after, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  temporary_restoration_passed=after <= before + RESTORATION_ALLOWANCE,
                  state_restored=state_identity(model) == before_state,
                  boundary="Uncached clean/donor captures, plan, native execution, full-vocabulary final-token readout, output delivery, synchronization and cleanup")
    return result


def literal_bank(model, record, masks, target, reference_profile="eager"):
    from .reference import native_reference
    target = Path(target)
    report_path = Path(str(target) + ".json")
    arrays_path = Path(str(target) + ".npz")
    identity = {name: list(map(int, record[name])) for name in ("input_ids", "donor_input_ids", "labels")}
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if report_path.exists():
        report = read(report_path)
        if digest(arrays_path) != report["arrays_sha256"]:
            raise ValueError("A completed canonical bank changed.")
        if report.get("input_identity", identity) not in (identity, identity_sha):
            raise ValueError("A saved canonical bank has different input token identities.")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            if not np.array_equal(arrays["masks"], masks):
                raise ValueError("A completed canonical bank has different masks.")
            return arrays["contrasts"].copy(), report
    started = time.perf_counter()
    graph_metadata = None
    if reference_profile == "native_graph":
        from .cuda_reference import NativeCudaReference
        with NativeCudaReference(model, record, isolated_worker=True) as original:
            value = original.evaluate(masks)
        graph_metadata = original.metadata
    elif reference_profile == "eager":
        value = native_reference(model, record, masks)
    else:
        raise ValueError("Unknown independent native audit profile.")
    contrasts = np.asarray(value["contrasts"], float)
    save_arrays(arrays_path, masks=masks, contrasts=contrasts,
                full_logits=value["full_logits"].numpy())
    report = {"seconds": time.perf_counter() - started,
              "input_identity": identity,
              "input_identity_sha256": identity_sha,
              "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path),
              "candidate_count": len(masks), "reference": "Original full-model hooks at batch one",
              "reference_profile": reference_profile, "graph_metadata": graph_metadata,
              "boundary": "Research-only independent canonical audit, recorded outside production request timing"}
    save(report_path, report)
    return contrasts, report


def measured_cell(model, record, masks, mode, batch, reference, path, metadata):
    path = Path(path)
    if path.exists():
        value = read(path)
        if digest(ROOT / value["arrays"]) != value["arrays_sha256"]:
            raise ValueError("A completed cell's raw observations changed.")
        return value
    try:
        value = request(model, record, masks, mode, batch)
    except torch.cuda.OutOfMemoryError as error:
        gc.collect()
        torch.cuda.empty_cache()
        value = {"completed": False, "qualified": False, "error_type": type(error).__name__,
                 "error": str(error), **metadata, "mode": mode, "batch": batch}
        save(path, value)
        return value
    vector = np.asarray(value.pop("contrasts"), float)
    comparison = errors(vector, reference)
    arrays_path = path.with_suffix(".npz")
    save_arrays(arrays_path, masks=masks, contrasts=vector, reference=reference)
    value.update(metadata, completed=True, comparison=comparison,
                 qualified=comparison["passed"] and value["temporary_restoration_passed"] and value["state_restored"],
                 arrays=str(arrays_path.relative_to(ROOT)), arrays_sha256=digest(arrays_path))
    save(path, value)
    return value


def source_manifest():
    sources = [ROOT / "src/routing_aware_atos/pythia_compiler_v1.py"]
    sources += sorted((ROOT / "experiments/pythia_compiler_study").glob("*.py"))
    shared = ROOT / "src/routing_aware_atos/pythia_shared_compiler_v1.py"
    if shared.exists():
        sources.append(shared)
    canonical = ROOT / "src/routing_aware_atos/pythia_canonical_compiler_v1.py"
    if canonical.exists():
        sources.append(canonical)
    packed = ROOT / "src/routing_aware_atos/pythia_packed_compiler_v1.py"
    if packed.exists():
        sources.append(packed)
    graph_operators = ROOT / "src/routing_aware_atos/pythia_graph_operators_v1.py"
    if graph_operators.exists():
        sources.append(graph_operators)
    sources += [ROOT / name for name in (
        "experiments/compiler_scale/protocol.py",
        "analyses/qualify_pythia_cuda_reference_v1.py",
        "analyses/qualify_pythia_packed_compiler_v1.py",
        "analyses/qualify_pythia_graph_packed_v1.py",
        "analyses/finalize_pythia_development_v1.py",
        "analyses/audit_pythia_local_study_v1.py")]
    return {str(path.relative_to(ROOT)): digest(path) for path in sources}


def freeze():
    path = HOME / "registration_v1.json"
    current = source_manifest()
    if path.exists():
        previous = read(path)
        if previous["sources"] != current:
            raise ValueError("A frozen runtime source changed. Preserve and amend the study explicitly.")
        if previous["inputs_sha256"] != digest(HOME / "inputs.json"):
            raise ValueError("The frozen study inputs changed.")
        for key, expected in previous.get("development_choice_sha256", {}).items():
            if digest(OUT / key / "development/choice.json") != expected:
                raise ValueError("A frozen development choice changed.")
        for field, filename in (("development_finalization_sha256", "development_finalization_v1.json"),
                                ("capacity_cap_amendment_sha256", "capacity_cap_amendment_v1.json")):
            if field in previous and digest(HOME / filename) != previous[field]:
                raise ValueError("A frozen study amendment changed.")
        for receipts in previous.get("qualification_receipts", {}).values():
            for receipt in receipts.values():
                if digest(ROOT / receipt["path"]) != receipt["sha256"]:
                    raise ValueError("A bound qualification receipt changed.")
        return previous
    for key in ("70m", "160m", "410m"):
        if not (OUT / key / "development/choice.json").exists():
            raise ValueError("Finish all three development allocations before confirmation.")
    value = {"schema": "pythia_local_registration_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
             "sources": current, "inputs_sha256": digest(HOME / "inputs.json"),
             "design": read(HOME / "protocol_input_freeze_v1.json"),
             "development_choices": {key: read(OUT / key / "development/choice.json")
                                     for key in ("70m", "160m", "410m")},
             "checkpoint_suite": read(ROOT / "configs/finite_change/pythia_scaling_v1.json"),
             "research_audit_clock": "Canonical full-bank audits are recorded separately from production clocks.",
             "confirmation_started": False}
    extension = HOME / "shared_extension_protocol_v1.json"
    value["sharing_extension"] = read(extension)
    value["sharing_extension_sha256"] = digest(extension)
    adaptive = HOME / "adaptive_extension_protocol_v1.json"
    value["adaptive_extension"] = read(adaptive)
    value["adaptive_extension_sha256"] = digest(adaptive)
    geometry = HOME / "native_geometry_amendment_v1.json"
    value["native_geometry_amendment"] = read(geometry)
    value["native_geometry_amendment_sha256"] = digest(geometry)
    value["design"]["fixed_budget"]["methods"] = ["native", "compiled", "shared"]
    finalization_path = HOME / "development_finalization_v1.json"
    if not finalization_path.exists():
        raise ValueError("Publish all three source-qualified final development choices before freezing.")
    finalization = read(finalization_path)
    if finalization["choices"] != value["development_choices"]:
        raise ValueError("The final development allocation and installed choices differ.")
    value["development_finalization_sha256"] = digest(finalization_path)
    value["development_choice_sha256"] = {
        key: digest(OUT / key / "development/choice.json") for key in value["development_choices"]}
    value["qualification_receipts"] = finalization["qualification_receipts"]
    value["preserved_source_manifests"] = finalization.get("preserved_source_manifests", [])
    independent = finalization["independent_reference_profile"]
    value["canonical_audit_profile"] = "native_graph" if independent["mode"] == "native_graph" else "eager"
    value["independent_reference_profile"] = independent
    capacity_path = HOME / "capacity_cap_amendment_v1.json"
    capacity = read(capacity_path)
    if (capacity["candidate_cap"] != 16384 or capacity["seconds_per_method"] != 60
            or capacity["fraction"] != .20 or capacity["chunk_candidates"] != 64
            or capacity["confirmation_queries_executed"] != 0):
        raise ValueError("The prospective capacity amendment has an unexpected allocation.")
    value["capacity_cap_amendment"] = capacity
    value["capacity_cap_amendment_sha256"] = digest(capacity_path)
    value["design"]["fixed_budget"]["candidate_cap"] = capacity["candidate_cap"]
    # Keep the exact executable specification available after later paper edits.
    archive_paths = {ROOT / name for name in current}
    archive_paths.update((HOME / "inputs.json", HOME / "protocol_input_freeze_v1.json",
                          extension, adaptive, geometry, finalization_path, capacity_path,
                          ROOT / "configs/finite_change/pythia_scaling_v1.json"))
    for key in value["development_choices"]:
        archive_paths.add(OUT / key / "development/choice.json")
    for receipts in value["qualification_receipts"].values():
        archive_paths.update(ROOT / receipt["path"] for receipt in receipts.values())
    for manifest_link in value["preserved_source_manifests"]:
        manifest_path = ROOT / manifest_link["path"]
        if digest(manifest_path) != manifest_link["sha256"]:
            raise ValueError("A preserved source manifest changed before registration.")
        archive_paths.add(manifest_path)
        for entry in read(manifest_path)["sources"].values():
            snapshot = ROOT / entry["snapshot"]
            if digest(snapshot) != entry["sha256"] or entry["snapshot_sha256"] != entry["sha256"]:
                raise ValueError("A preserved executable source changed.")
            archive_paths.add(snapshot)
    archive = HOME / "registered_sources_v1.zip"
    if archive.exists():
        raise ValueError("Preserve the existing source archive before creating a different registration.")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for source in sorted(archive_paths):
            bundle.write(source, str(source.relative_to(ROOT)))
    value["source_archive"] = {"path": str(archive.relative_to(ROOT)), "sha256": digest(archive),
                               "files": len(archive_paths)}
    save(path, value)
    return value
