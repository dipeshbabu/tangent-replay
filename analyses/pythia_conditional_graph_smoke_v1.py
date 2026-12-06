"""Tiny public-API conditional graph smoke; CUDA executes only with --execute.

One original Torch Linear capture is cloned through documented active-capture
introspection, then called from a bounded WHILE graph. Custom device code uses
integer control only. This is not a Pythia experiment or a performance test.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from analyses.cache_pythia_conditional_cuda124_v1 import RECEIPT as DEVELOPMENT_RECEIPT


ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "artifacts/pythia_conditional_graph_smoke_v1"
DEFAULT_OUTPUT = HOME / "trial_v3"
ALLOWANCE = 16 * 1024**2
_QUARANTINE = []
GUARD_SOURCE = r"""
#include <cuda_runtime.h>
extern "C" __global__ void conditional_guard(unsigned int *counter,
    const unsigned int *trip_count, cudaGraphConditionalHandle handle,
    unsigned int initialize) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    if (initialize) *counter = 0;
    else *counter = *counter + 1;
    cudaGraphSetConditional(handle, *counter < *trip_count ? 1u : 0u);
  }
}
"""


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def checked(value, label):
    if int(value[0]) != 0:
        raise RuntimeError(label + " returned " + str(value[0]))
    values = value[1:]
    return values[0] if len(values) == 1 else values


def development_inputs():
    receipt = json.loads(DEVELOPMENT_RECEIPT.read_bytes())
    files = []
    for component in receipt["components"]:
        if not component["version"].startswith("12.4."):
            raise ValueError("The controller requires matching official CUDA 12.4 inputs.")
        if component["archive_bytes"] > 64 * 1024**2:
            raise ValueError("A development component exceeds its prospective size cap.")
        archive = ROOT / component["archive"]
        if digest(archive) != component["archive_sha256"]:
            raise ValueError("An official development archive changed.")
        for record in component["files"]:
            path = (ROOT / record["path"]).resolve()
            if not path.is_relative_to((ROOT / ".tmp").resolve()) or digest(path) != record["sha256"]:
                raise ValueError("A private development file changed or escaped its cache.")
            files.append(path)
    runtime = [path for path in files if path.name == "cuda_runtime.h"]
    crt = [path for path in files if path.name == "host_defines.h" and path.parent.name == "crt"]
    devrt = [path for path in files if path.name == "cudadevrt.lib"]
    if len(runtime) != 1 or len(crt) != 1 or len(devrt) != 1:
        raise ValueError("Matching runtime headers, compiler headers and device runtime must all be present.")
    return {"receipt": str(DEVELOPMENT_RECEIPT.relative_to(ROOT)), "sha256": digest(DEVELOPMENT_RECEIPT),
            "include_paths": [str(runtime[0].parent), str(crt[0].parent.parent)],
            "device_runtime": str(devrt[0]), "device_runtime_sha256": digest(devrt[0])}


def freeze(output):
    from analyses import continue_pythia_virtual_readout_v1 as repair

    output = Path(output)
    if not output.resolve().is_relative_to(ROOT):
        raise ValueError("The isolated smoke evidence must remain in the workspace.")
    dependencies = {"cuda_python": repair.base.dependency_identity(), "pywin32": repair.pywin32_identity(),
                    "development_inputs": development_inputs()}
    names = ("analyses/pythia_conditional_graph_smoke_v1.py",
             "analyses/cache_pythia_conditional_cuda124_v1.py",
             "analyses/continue_pythia_virtual_readout_v1.py",
             "analyses/qualify_pythia_virtual_readout_v1.py",
             "experiments/pythia_compiler_study/cuda_reference.py")
    value = {"schema": "pythia_conditional_linear_smoke_protocol_v1",
             "sources": {name: digest(ROOT / name) for name in names}, "dependencies": dependencies,
             "operator": "Original Torch nn.Linear(8,8,bias=True), FP32, eval, native[1,4,8]",
             "torch": "2.6.0+cu124", "cuda": "12.4", "tf32": False,
             "context_acquisition": "Borrow current driver context only after one real one-byte Torch CUDA allocation; no driver context creation or selection.",
             "capture_count": 1, "cases": [{"input": "first", "iterations": 3},
                                            {"input": "second_distinct", "iterations": 3},
                                            {"input": "third_distinct", "iterations": 0}],
             "qualification": "Exact original FP32 bits, integer iteration count, original module state/hooks, recursive node types and 16MiB temporary restoration.",
             "guard_source_sha256": hashlib.sha256(GUARD_SOURCE.encode()).hexdigest(),
             "lifetime": "Parent exec, parent graph, standalone clones, guard module/linker, Torch graph reset, captured tensor references, shared workspace token.",
             "allocation_or_shape_sweep": False, "pythia_forward_calls": 0,
             "performance_claim": None, "environment_changes": 0,
             "execution": "Only the root-owned isolated CUDA worker may use --execute."}
    path = output / "protocol_receipt.json"
    if path.exists():
        previous = json.loads(path.read_bytes())
        previous.pop("created_utc", None)
        if previous != value:
            raise ValueError("Preserve a changed smoke allocation/source as a separate trial.")
    else:
        save(path, {**value, "created_utc": datetime.now(timezone.utc).isoformat()})
    return dependencies, path


class Owners:
    """Explicit reverse dependency cleanup, also used by CPU rollback tests."""
    ORDER = ("parent_exec", "parent_graph", "primitive_clone", "guard_module", "link_state",
             "torch_graph", "captured_tensors", "workspace_token")

    def __init__(self):
        self.callbacks = {}
        self.events = []
        self.errors = []

    def set(self, name, close):
        if name not in self.ORDER or name in self.callbacks:
            raise ValueError("An owned smoke resource has an invalid or duplicate identity.")
        self.callbacks[name] = close

    def close(self):
        for name in self.ORDER:
            callback = self.callbacks.get(name)
            if callback is None:
                continue
            try:
                callback()
                self.events.append(name)
            except Exception as error:
                self.errors.append({"resource": name, "type": type(error).__name__, "message": str(error)})
                # A live parent must keep every backing owner alive. No unsafe
                # fall-through to pool/module destruction after a destroy error.
                break
            else:
                self.callbacks.pop(name, None)
        return not self.callbacks and not self.errors


def exact_fp32(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or actual.dtype != np.float32 or expected.dtype != np.float32:
        return False
    return bool(np.isfinite(actual).all() and np.isfinite(expected).all()
                and np.array_equal(np.ascontiguousarray(actual).view(np.uint32),
                                   np.ascontiguousarray(expected).view(np.uint32)))


def inspect_nodes(cuda, graph):
    """Reject every unsupported node recursively, before building a conditional."""
    _, count = checked(cuda.cuGraphGetNodes(graph, 0), "graph node count")
    nodes, count = checked(cuda.cuGraphGetNodes(graph, count), "graph nodes")
    allowed = {"CU_GRAPH_NODE_TYPE_KERNEL", "CU_GRAPH_NODE_TYPE_MEMCPY", "CU_GRAPH_NODE_TYPE_MEMSET",
               "CU_GRAPH_NODE_TYPE_EMPTY", "CU_GRAPH_NODE_TYPE_GRAPH"}
    values = []
    for node in nodes:
        kind = checked(cuda.cuGraphNodeGetType(node), "graph node type")
        name = kind.name
        if name not in allowed:
            raise ValueError("The native primitive contains an unsupported conditional-body node: " + name)
        row = {"type": name}
        if name == "CU_GRAPH_NODE_TYPE_GRAPH":
            child = checked(cuda.cuGraphChildGraphNodeGetGraph(node), "child graph")
            row["children"] = inspect_nodes(cuda, child)
        values.append(row)
    if not values:
        raise ValueError("The native Linear capture unexpectedly contains no GPU work.")
    return values


def compile_guard(cuda, nvrtc, development, capability, owners):
    program = checked(nvrtc.nvrtcCreateProgram(GUARD_SOURCE.encode(), b"conditional_guard.cu", 0, [], []), "create NVRTC program")
    options = [b"--std=c++14", b"--relocatable-device-code=true",
               ("--gpu-architecture=compute_" + str(capability[0]) + str(capability[1])).encode()]
    options += [("--include-path=" + path).encode() for path in development["include_paths"]]
    try:
        status = nvrtc.nvrtcCompileProgram(program, len(options), options)
        log_size = checked(nvrtc.nvrtcGetProgramLogSize(program), "guard log size")
        log = bytearray(log_size)
        checked(nvrtc.nvrtcGetProgramLog(program, log), "guard log")
        if int(status[0]) != 0:
            raise RuntimeError("NVRTC guard compilation failed: " + bytes(log).decode(errors="replace"))
        size = checked(nvrtc.nvrtcGetPTXSize(program), "guard PTX size")
        if size > 1024**2:
            raise ValueError("The tiny integer guard exceeded its 1MiB code bound.")
        ptx = bytearray(size)
        checked(nvrtc.nvrtcGetPTX(program, ptx), "guard PTX")
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program), "destroy NVRTC program")
    state = checked(cuda.cuLinkCreate(0, [], []), "create guard linker")
    owners.set("link_state", lambda: checked(cuda.cuLinkDestroy(state), "destroy guard linker"))
    checked(cuda.cuLinkAddData(state, cuda.CUjitInputType.CU_JIT_INPUT_PTX, ptx, len(ptx), b"conditional_guard.ptx", 0, [], []), "link guard PTX")
    checked(cuda.cuLinkAddFile(state, cuda.CUjitInputType.CU_JIT_INPUT_LIBRARY, development["device_runtime"].encode(), 0, [], []), "link CUDA12.4 device runtime")
    image, image_size = checked(cuda.cuLinkComplete(state), "complete guard link")
    if image_size > 8 * 1024**2:
        raise ValueError("The linked tiny guard exceeded its 8MiB image bound.")
    module = checked(cuda.cuModuleLoadData(image), "load guard module")
    owners.set("guard_module", lambda: checked(cuda.cuModuleUnload(module), "unload guard module"))
    function = checked(cuda.cuModuleGetFunction(module, b"conditional_guard"), "guard function")
    return function, {"ptx_sha256": hashlib.sha256(ptx).hexdigest(), "linked_image_bytes": image_size,
                      "options": [value.decode() for value in options], "custom_math": "uint32 only; no custom floating-point arithmetic"}


def add_guard(cuda, graph, dependencies, function, counter, trips, handle, initialize):
    params = cuda.CUDA_KERNEL_NODE_PARAMS()
    params.func = function
    params.gridDimX = params.gridDimY = params.gridDimZ = 1
    params.blockDimX = params.blockDimY = params.blockDimZ = 1
    params.sharedMemBytes = 0
    params.kernelParams = ((counter.data_ptr(), trips.data_ptr(), int(handle), int(initialize)),
                           (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_uint))
    node = checked(cuda.cuGraphAddKernelNode(graph, dependencies or None, len(dependencies), params), "add integer guard")
    return node, params


def add_copy(cuda, graph, dependencies, source, destination, context):
    params = cuda.CUDA_MEMCPY3D()
    params.srcMemoryType = params.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
    params.srcDevice = cuda.CUdeviceptr(source.data_ptr())
    params.dstDevice = cuda.CUdeviceptr(destination.data_ptr())
    params.WidthInBytes = source.numel() * source.element_size()
    params.srcPitch = params.dstPitch = params.WidthInBytes
    params.srcHeight = params.dstHeight = params.Height = params.Depth = 1
    return checked(cuda.cuGraphAddMemcpyNode(graph, dependencies or None, len(dependencies), params, context), "add device copy")


def model_stamp(model):
    return (tuple((name, id(value), value._version, str(value.device), str(value.dtype)) for name, value in model.named_parameters()),
            tuple((id(module), module.training, tuple(module._forward_hooks), tuple(module._forward_pre_hooks)) for module in model.modules()))


def torch_current_context(torch, cuda):
    """Borrow Torch's current context after a real allocation triggers lazy setup.

    No context is created or selected through the driver API. The returned
    one-byte anchor remains owned by the caller through graph destruction.
    """
    torch.cuda.init()
    anchor = torch.empty(1, device="cuda", dtype=torch.uint8)
    context = checked(cuda.cuCtxGetCurrent(), "current Torch context after allocation")
    if int(context) == 0:
        raise RuntimeError("The real Torch CUDA allocation did not establish a current context.")
    return context, anchor


def execute(output):
    """Root-owned isolated worker only; this function performs the tiny GPU gate."""
    from analyses import continue_pythia_virtual_readout_v1 as repair

    dependencies, receipt = freeze(output)
    output = Path(output)
    report_path = output / "report.json"
    if report_path.exists():
        return json.loads(report_path.read_bytes())
    owners = Owners()
    failures, observed, raw = [], [], {}
    resources = {}
    capture_active = False
    requires_fresh_worker = False
    captured = {}
    started = time.perf_counter()
    with repair.scoped_worker_bootstrap(dependencies) as bootstrap:
        import torch
        from cuda import cuda, nvrtc
        from experiments.pythia_compiler_study.cuda_reference import register_graph_owner, release_graph_owner

        if str(torch.__version__) != "2.6.0+cu124" or torch.version.cuda != "12.4":
            raise RuntimeError("The smoke must use the pinned Torch2.6 CUDA12.4 environment.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        context, context_anchor = torch_current_context(torch, cuda)
        capability = tuple(torch.cuda.get_device_capability())
        resources["environment"] = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                                    "gpu": torch.cuda.get_device_name(), "capability": list(capability),
                                    "driver_api": int(checked(cuda.cuDriverGetVersion(), "driver API version")),
                                    "tf32": False}
        version = checked(nvrtc.nvrtcVersion(), "NVRTC version")
        if version[:2] != (12, 4):
            raise RuntimeError("The smoke requires the pinned CUDA12.4 NVRTC implementation.")
        module = torch.nn.Linear(8, 8, bias=True, device="cuda", dtype=torch.float32).eval().requires_grad_(False)
        with torch.inference_mode():
            module.weight.copy_((torch.arange(64, device="cuda", dtype=torch.float32).reshape(8, 8) % 7 - 3) / 32)
            module.bias.copy_(torch.arange(8, device="cuda", dtype=torch.float32) / 64)
            first = torch.arange(32, device="cuda", dtype=torch.float32).reshape(1, 4, 8) / 32
            cases = (("first", first, 3), ("second_distinct", -first + .125, 3), ("third_distinct", first + 1, 0))
            references = []
            for name, value, repeats in cases:
                literal = value.clone()
                for _ in range(repeats):
                    literal = module(literal)
                references.append(literal.cpu().numpy().copy())
                raw[name + "_input"] = value.cpu().numpy().copy()
            del literal
            captured["input"] = torch.empty_like(first)
            captured["counter"] = torch.zeros(1, device="cuda", dtype=torch.int32)
            captured["trips"] = torch.zeros(1, device="cuda", dtype=torch.int32)
        before_model = model_stamp(module)
        before_parameters = {name: value.detach().cpu().clone() for name, value in module.named_parameters()}
        torch.cuda.synchronize()
        before_memory = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        token = register_graph_owner(torch.device("cuda:0"))
        owners.set("workspace_token", lambda: resources.update(workspace_cleanup=release_graph_owner(token, True)))
        owners.set("captured_tensors", lambda: captured.clear())
        graph = torch.cuda.CUDAGraph()
        owners.set("torch_graph", graph.reset)
        stream = torch.cuda.Stream()
        try:
            function, compilation = compile_guard(cuda, nvrtc, dependencies["development_inputs"], capability, owners)
            with torch.cuda.stream(stream), torch.inference_mode():
                captured["input"].copy_(first)
                warm = module(captured["input"])
                del warm
                torch.cuda.synchronize()
                graph.capture_begin()
                capture_active = True
                try:
                    captured["output"] = module(captured["input"])
                    status, capture_id, raw_graph, dependencies_out, dependency_count = checked(cuda.cuStreamGetCaptureInfo(cuda.CUstream(stream.cuda_stream)), "active native capture")
                    if status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
                        raise RuntimeError("Native graph introspection did not observe an active capture.")
                    clone = checked(cuda.cuGraphClone(raw_graph), "clone native capture before capture_end")
                    owners.set("primitive_clone", lambda: checked(cuda.cuGraphDestroy(clone), "destroy standalone native clone"))
                finally:
                    try:
                        graph.capture_end()
                        capture_active = False
                    except Exception:
                        requires_fresh_worker = True
                        raise
            node_types = inspect_nodes(cuda, clone)
            parent = checked(cuda.cuGraphCreate(0), "create parent graph")
            owners.set("parent_graph", lambda: checked(cuda.cuGraphDestroy(parent), "destroy conditional parent graph"))
            handle = checked(cuda.cuGraphConditionalHandleCreate(parent, context, 0, 0), "create WHILE handle")
            initial, initial_params = add_guard(cuda, parent, [], function, captured["counter"], captured["trips"], handle, 1)
            initialized = add_copy(cuda, parent, [initial], captured["input"], captured["output"], context)
            params = cuda.CUgraphNodeParams()
            params.type = cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
            params.conditional.handle = handle
            params.conditional.type = cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE
            params.conditional.size = 1
            params.conditional.ctx = context
            conditional = checked(cuda.cuGraphAddNode(parent, [initialized], 1, params), "add WHILE node")
            body = params.conditional.phGraph_out[0]
            child = checked(cuda.cuGraphAddChildGraphNode(body, None, 0, clone), "add original native child")
            copied = add_copy(cuda, body, [child], captured["output"], captured["input"], context)
            advance, advance_params = add_guard(cuda, body, [copied], function, captured["counter"], captured["trips"], handle, 0)
            executable = checked(cuda.cuGraphInstantiate(parent, 0), "instantiate conditional graph")
            owners.set("parent_exec", lambda: checked(cuda.cuGraphExecDestroy(executable), "destroy parent executable"))
            with torch.inference_mode():
                for (name, value, repeats), expected in zip(cases, references):
                    captured["input"].copy_(value)
                    captured["trips"].fill_(repeats)
                    checked(cuda.cuGraphLaunch(executable, cuda.CUstream(torch.cuda.current_stream().cuda_stream)), "launch conditional parent")
                    torch.cuda.synchronize()
                    actual = captured["output"].cpu().numpy().copy()
                    count = int(captured["counter"].cpu()[0])
                    raw[name + "_actual"], raw[name + "_reference"] = actual, expected
                    observed.append({"input": name, "iterations": repeats, "observed_iterations": count,
                                     "exact_fp32": exact_fp32(actual, expected), "counter_correct": count == repeats})
            resources.update(native_node_types=node_types, compilation=compilation,
                             original_capture_id=int(capture_id), original_graph_cloned_before_capture_end=True,
                             capture_count=1, node_context="Current Torch context; conditional instantiation validates contained kernels",
                             parent_shapes=[1, 4, 8])
        except Exception as error:
            failures.append({"stage": "smoke", "type": type(error).__name__, "message": str(error)})
        finally:
            if capture_active:
                requires_fresh_worker = True
            if not capture_active:
                try:
                    torch.cuda.synchronize()
                    closed = owners.close()
                    gc.collect()
                    torch.cuda.synchronize()
                except Exception as error:
                    closed = False
                    failures.append({"stage": "cleanup_synchronization", "type": type(error).__name__, "message": str(error)})
            else:
                closed = False
                failures.append({"stage": "capture_rollback", "type": "FreshWorkerRequired",
                                 "message": "Capture termination failed; preserve all backing owners until isolated process exit."})
            if not closed:
                requires_fresh_worker = True
                _QUARANTINE.append((owners, captured, graph, stream, module, cases, context_anchor))
        state_restored = False
        after_memory = peak_memory = None
        if not requires_fresh_worker:
            try:
                state_restored = model_stamp(module) == before_model and all(torch.equal(value.detach().cpu(), before_parameters[name]) for name, value in module.named_parameters())
                after_memory = torch.cuda.memory_allocated()
                peak_memory = torch.cuda.max_memory_allocated()
            except Exception as error:
                requires_fresh_worker = True
                failures.append({"stage": "postconditions", "type": type(error).__name__, "message": str(error)})
        restored = after_memory is not None and after_memory <= before_memory + ALLOWANCE
        arrays_path = output / "observations.npz"
        np.savez_compressed(arrays_path, **raw)
        report = {"schema": "pythia_conditional_linear_smoke_result_v1", "protocol_receipt_sha256": digest(receipt),
                  "cases": observed, "failures": failures, "cleanup_events": owners.events, "cleanup_errors": owners.errors,
                  "closed": closed, "requires_fresh_worker": requires_fresh_worker,
                  "state_restored": state_restored, "before_allocated_bytes": before_memory,
                  "after_allocated_bytes": after_memory, "temporary_restoration_passed": restored,
                  "peak_allocated_bytes": peak_memory, "resources": resources,
                  "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path),
                  "seconds": time.perf_counter() - started, "bootstrap": bootstrap,
                  "pythia_forward_calls": 0, "performance_claim": None,
                  "passed": len(observed) == 3 and all(row["exact_fp32"] and row["counter_correct"] for row in observed)
                            and not failures and closed and state_restored and restored}
        save(report_path, report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    _, receipt = freeze(args.output)
    if not args.execute:
        print(json.dumps({"prepared": True, "receipt": str(receipt), "cuda_imports": 0}))
        return
    value = execute(args.output)
    print(json.dumps({"passed": value["passed"], "cases": value["cases"], "closed": value["closed"], "pythia_forward_calls": 0}))
    if not value["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
