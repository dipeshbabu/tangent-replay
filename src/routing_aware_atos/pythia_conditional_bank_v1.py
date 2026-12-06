"""Feature-gated native node-bank prototype using one GPU WHILE controller.

This unregistered correctness prototype is limited to 64 development masks and
constructed/70M-sized native parallel models. It compares IF skipping with the
same GPU loop that always computes and then substitutes donors. Original full-T
normalization/readout is used per candidate; no advantage over packed primary
controls is claimed. CUDA imports and work require the exact tiny smoke gate.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from analyses.pythia_conditional_graph_smoke_v1 import Owners, checked, exact_fp32, inspect_nodes, torch_current_context, development_inputs


ROOT = Path(__file__).resolve().parents[2]
SMOKE_REPORT = Path("artifacts/pythia_conditional_graph_smoke_v1/trial_v3/report.json")
ALLOWANCE = 16 * 1024**2
_QUARANTINE = []
CONTROLLER_SOURCE = r"""
#include <cuda_runtime.h>
extern "C" __global__ void initialize_bank(unsigned int *cursor,
 const unsigned int *n, unsigned int *counts, unsigned int layers,
 cudaGraphConditionalHandle loop) {
 if (blockIdx.x == 0 && threadIdx.x == 0) {
  *cursor=0; for(unsigned int j=0;j<2*layers;++j) counts[j]=0;
  cudaGraphSetConditional(loop,*n>0?1u:0u);
 }
}
extern "C" __global__ void select_components(const unsigned char *masks,
 const unsigned int *cursor, const unsigned int *force, unsigned int nodes,
 unsigned int heads, unsigned int layer, unsigned char *head_mask,
 unsigned char *attention_keep, unsigned char *mlp_keep,
 cudaGraphConditionalHandle attention, cudaGraphConditionalHandle mlp) {
 if(blockIdx.x == 0 && threadIdx.x == 0) {
  unsigned int offset=(*cursor)*nodes+layer*(heads+1),any=0;
  for(unsigned int h=0;h<heads;++h){head_mask[h]=masks[offset+h];any|=head_mask[h];}
  attention_keep[0]=(unsigned char)(any!=0);mlp_keep[0]=masks[offset+heads];
  cudaGraphSetConditional(attention,(*force||any)?1u:0u);
  cudaGraphSetConditional(mlp,(*force||mlp_keep[0])?1u:0u);
 }
}
extern "C" __global__ void mark_executed(unsigned int *counts,unsigned int index) {
 if(blockIdx.x == 0 && threadIdx.x == 0) counts[index]+=1;
}
extern "C" __global__ void store_native_bits(const unsigned int *contrast,
 const unsigned int *logits,unsigned int *output,const unsigned int *cursor,
 unsigned int capacity,unsigned int vocabulary,unsigned int save_logits) {
 unsigned int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j==0) output[*cursor]=contrast[0];
 if(save_logits&&j<vocabulary) output[capacity+(*cursor)*vocabulary+j]=logits[j];
}
extern "C" __global__ void advance_bank(unsigned int *cursor,
 const unsigned int *n,cudaGraphConditionalHandle loop) {
 if(blockIdx.x == 0 && threadIdx.x == 0){*cursor+=1;cudaGraphSetConditional(loop,*cursor<*n?1u:0u);}
}
extern "C" __global__ void finish_bank(const unsigned int *cursor,
 const unsigned int *counts,unsigned int *output,unsigned int tail,unsigned int layers) {
 unsigned int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j==0)output[tail]=*cursor;
 if(j<2*layers)output[tail+1+j]=counts[j];
}
"""


class FeatureGateUnavailable(RuntimeError):
    pass


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inside(root, name):
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise FeatureGateUnavailable("Smoke evidence escaped its workspace.")
    return path


def require_smoke_gate(root=ROOT):
    """Read-only admission, before any prototype CUDA import or operation."""
    root = Path(root)
    report_path = root / SMOKE_REPORT
    if not report_path.is_file():
        raise FeatureGateUnavailable("The exact conditional smoke trial_v3 has not passed; prototype execution is disabled.")
    report = json.loads(report_path.read_bytes())
    protocol_path = report_path.parent / "protocol_receipt.json"
    if not protocol_path.is_file() or digest(protocol_path) != report.get("protocol_receipt_sha256"):
        raise FeatureGateUnavailable("The tiny smoke allocation changed or is missing.")
    protocol = json.loads(protocol_path.read_bytes())
    for name, expected in protocol.get("sources", {}).items():
        path = _inside(root, name)
        if not path.is_file() or digest(path) != expected:
            raise FeatureGateUnavailable("A source bound by the tiny smoke changed.")
    if (report.get("schema") != "pythia_conditional_linear_smoke_result_v1"
            or protocol.get("schema") != "pythia_conditional_linear_smoke_protocol_v1"
            or protocol.get("capture_count") != 1 or protocol.get("torch") != "2.6.0+cu124"
            or protocol.get("cuda") != "12.4"
            or "analyses/pythia_conditional_graph_smoke_v1.py" not in
               {str(name).replace("\\", "/") for name in protocol.get("sources", {})}):
        raise FeatureGateUnavailable("The tiny gate does not bind the required native profile.")
    before, after = report.get("before_allocated_bytes"), report.get("after_allocated_bytes")
    measured = type(before) is int and type(after) is int and min(before, after) >= 0
    valid = (report.get("passed") is True and report.get("closed") is True
             and report.get("state_restored") is True and report.get("temporary_restoration_passed") is True
             and not report.get("requires_fresh_worker") and not report.get("failures")
             and not report.get("cleanup_errors") and report.get("cleanup_events") == list(Owners.ORDER)
             and measured and after <= before + ALLOWANCE
             and report.get("resources", {}).get("capture_count") == 1
             and report.get("resources", {}).get("original_graph_cloned_before_capture_end") is True)
    if not valid:
        raise FeatureGateUnavailable("The tiny smoke did not pass exactness, state, capture and resource closure.")
    arrays_path = _inside(root, report["arrays"])
    if not arrays_path.is_file() or digest(arrays_path) != report.get("arrays_sha256"):
        raise FeatureGateUnavailable("Tiny smoke raw observations changed.")
    expected_cases = (("first", 3), ("second_distinct", 3), ("third_distinct", 0))
    if [(row.get("input"), row.get("iterations")) for row in report.get("cases", [])] != list(expected_cases):
        raise FeatureGateUnavailable("The tiny smoke omits the declared3/3/0 replay sequence.")
    with np.load(arrays_path, allow_pickle=False) as arrays:
        for row, (name, count) in zip(report["cases"], expected_cases):
            actual, expected, value = (arrays[name + suffix] for suffix in ("_actual", "_reference", "_input"))
            if (actual.shape != (1, 4, 8) or not exact_fp32(actual, expected)
                    or type(row.get("observed_iterations")) is not int or row.get("observed_iterations") != count or row.get("counter_correct") is not True
                    or row.get("exact_fp32") is not True or count == 0 and not exact_fp32(actual, value)):
                raise FeatureGateUnavailable("Tiny smoke raw outputs/counters do not pass the fixed gate.")
        if np.array_equal(arrays["first_input"], arrays["second_distinct_input"]):
            raise FeatureGateUnavailable("The replay gate did not change the input.")
    return {"report": str(SMOKE_REPORT), "report_sha256": digest(report_path),
            "protocol_sha256": digest(protocol_path), "arrays_sha256": digest(arrays_path),
            "environment": report["resources"]["environment"]}


def validate_masks(masks, layers, heads):
    if type(layers) is not int or type(heads) is not int or min(layers, heads) < 1:
        raise ValueError("Positive integer layer/head geometry is required.")
    values = np.asarray(masks)
    if values.ndim != 2 or not 1 <= len(values) <= 64 or values.shape[1] != layers * (heads + 1):
        raise ValueError("The prototype admits one through64 development masks with the native component geometry.")
    if values.dtype != bool and (not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values)
                                 or not np.isfinite(values).all() or not np.all((values == 0) | (values == 1))):
        raise ValueError("Native node masks must contain finite binary values.")
    return np.ascontiguousarray(values, dtype=bool)


def expected_branch_counts(masks, layers, heads, skip_excluded):
    values = validate_masks(masks, layers, heads).reshape(-1, layers, heads + 1)
    if not skip_excluded:
        return [len(values)] * layers, [len(values)] * layers
    return values[:, :, :heads].any(axis=2).sum(axis=0).tolist(), values[:, :, heads].sum(axis=0).tolist()


def _context_stamp(context):
    values = (context.input_ids, context.donor_ids, context.embedding, context.clean_logits,
              context.position_ids, context.cache_position, context.causal_mask,
              *context.position_embeddings, *context.donor_heads, *context.donor_attention, *context.donor_mlp)
    return (id(context), tuple(context.labels), tuple((id(value), value.data_ptr(), tuple(value.shape),
            None if value.is_inference() else value._version) for value in values if value is not None))


class NativeConditionalBank:
    """Owned public-API graph composition; caller must explicitly close it."""
    def __init__(self, context, masks, *, return_logits=True, isolated_worker=False):
        self._gate = require_smoke_gate()
        self._closed = False
        self._capture_active = False
        self._owners = Owners()
        self._clones, self._graphs, self._capture_outputs = [], [], []
        self._tensors = {}
        self._readout = None
        self._bootstrap = None
        self._metadata = {"implementation": "native_conditional_bank_correctness_v1", "closed": False,
                          "feature_gate": self._gate, "captures": [], "cleanup_events": [], "cleanup_errors": [],
                          "requires_fresh_worker": False, "readout_profile": "Original full-T/full-vocabulary readout per candidate",
                          "scope": "64-development-mask correctness prototype; no packed-readout or performance superiority claim."}
        self._context, self._model = context, context.model
        self._layers, self._heads = context.model.config.num_hidden_layers, context.model.config.num_attention_heads
        self._masks = validate_masks(masks, self._layers, self._heads)
        self._capacity = len(self._masks)
        self._return_logits = bool(return_logits)
        if not (1 <= self._layers <= 6 and 1 <= self._heads <= 8 and context.model.config.hidden_size <= 512
                and context.model.config.vocab_size <= 50304 and context.input_ids.shape[1] <= 96):
            raise ValueError("This bounded prototype covers constructed and70M-sized models only.")
        try:
            from analyses import continue_pythia_virtual_readout_v1 as repair
            dependencies = {"cuda_python": repair.base.dependency_identity(), "pywin32": repair.pywin32_identity()}
            self._development = development_inputs()
            self._bootstrap = repair.scoped_worker_bootstrap(dependencies)
            self._bootstrap.__enter__()
            import torch
            from cuda import cuda, nvrtc
            from experiments.pythia_compiler_study.cuda_reference import model_identity, register_graph_owner, release_graph_owner
            self._torch, self._cuda, self._nvrtc = torch, cuda, nvrtc
            self._model_identity = model_identity
            if str(torch.__version__) != "2.6.0+cu124" or torch.version.cuda != "12.4":
                raise ValueError("The prototype requires the pinned Torch2.6 CUDA12.4 profile.")
            if (not self._model.config.use_parallel_residual or self._model.config._attn_implementation != "eager"
                    or any(module.training for module in self._model.modules())
                    or any(value.dtype != torch.float32 or value.device.type != "cuda" for value in self._model.parameters())
                    or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
                    or torch.get_float32_matmul_precision() != "highest"):
                raise ValueError("Original deterministic resident native parallel FP32/eager execution is required.")
            if any(value.device != context.embedding.device for value in self._model.parameters()) or context.embedding.device.index not in (None, 0):
                raise ValueError("The bounded smoke profile requires one resident CUDA0 model.")
            if any(not value.is_contiguous() for value in (context.embedding, *context.donor_attention, *context.donor_mlp)):
                raise ValueError("Native graph copy operands must own contiguous original full-token rows.")
            self._driver_context, anchor = torch_current_context(torch, cuda)
            self._tensors["context_anchor"] = anchor
            if torch.cuda.get_device_name() != self._gate["environment"]["gpu"] or list(torch.cuda.get_device_capability()) != self._gate["environment"]["capability"]:
                raise FeatureGateUnavailable("The primitive smoke did not admit this GPU profile.")
            self._initial_model = model_identity(self._model)
            self._initial_context = _context_stamp(context)
            torch.cuda.synchronize()
            self._before = torch.cuda.memory_allocated()
            token = register_graph_owner(anchor.device)
            self._owners.set("workspace_token", lambda: self._metadata.update(workspace_cleanup=release_graph_owner(token, isolated_worker)))
            self._owners.set("captured_tensors", self._clear_tensors)
            self._owners.set("torch_graph", self._reset_graphs)
            self._owners.set("primitive_clone", self._destroy_clones)
            self._stream = torch.cuda.Stream()
            with torch.inference_mode():
                template = context.embedding
                self._tensors.update(residual=template.clone(), attention=torch.zeros_like(template), mlp=torch.zeros_like(template),
                    head_mask=torch.ones(self._heads, device=template.device, dtype=torch.bool),
                    attention_keep=torch.ones(1, device=template.device, dtype=torch.bool),
                    mlp_keep=torch.ones(1, device=template.device, dtype=torch.bool),
                    masks=torch.empty((self._capacity, self._layers * (self._heads + 1)), device=template.device, dtype=torch.bool),
                    cursor=torch.zeros(1, device=template.device, dtype=torch.int32), n=torch.zeros(1, device=template.device, dtype=torch.int32),
                    force=torch.zeros(1, device=template.device, dtype=torch.int32),
                    counts=torch.zeros(2 * self._layers, device=template.device, dtype=torch.int32))
                vocabulary = self._model.config.vocab_size
                self._tail = self._capacity + (self._capacity * vocabulary if self._return_logits else 0)
                self._tensors["output"] = torch.empty(self._tail + 1 + 2 * self._layers, device=template.device, dtype=torch.float32)
            self._check_payload()
            self._functions = self._compile_controller()
            attention, mlp = [], []
            from .pythia_canonical_compiler_v1 import _preprojection, _project
            for layer, block in enumerate(self._model.gpt_neox.layers):
                def attention_op(layer=layer, block=block):
                    vectors = _preprojection(context, block, self._tensors["residual"])
                    value = _project(context, block, vectors, self._tensors["head_mask"], layer)
                    selected = torch.where(self._tensors["attention_keep"].reshape(1, 1, 1), value, context.donor_attention[layer])
                    self._tensors["attention"].copy_(selected)
                    return value, selected
                def mlp_op(layer=layer, block=block):
                    value = block.mlp(block.post_attention_layernorm(self._tensors["residual"]))
                    selected = torch.where(self._tensors["mlp_keep"].reshape(1, 1, 1), value, context.donor_mlp[layer])
                    self._tensors["mlp"].copy_(selected)
                    return value, selected
                attention.append(self._capture("attention", attention_op, layer)[0])
                mlp.append(self._capture("mlp", mlp_op, layer)[0])
            def merge_op():
                value = self._tensors["mlp"] + self._tensors["attention"] + self._tensors["residual"]
                self._tensors["residual"].copy_(value)
                return value
            merge, _ = self._capture("ordered_merge", merge_op, None)
            def readout_op():
                normalized = self._model.gpt_neox.final_layer_norm(self._tensors["residual"])
                logits = self._model.embed_out(normalized)
                first, second = context.labels
                contrast = logits[0, -1, first] - logits[0, -1, second]
                return normalized, logits, contrast
            readout, self._readout = self._capture("full_T_readout", readout_op, None)
            logits = self._readout[1]
            if tuple(logits.stride()) != (context.input_ids.shape[1] * vocabulary, vocabulary, 1):
                raise ValueError("The native readout does not have the admitted contiguous full-T layout.")
            self._build_parent(attention, mlp, merge, readout)
            self._validate()
            self._metadata["candidate_capacity"] = self._capacity
            self._metadata["native_geometry"] = {"candidate_batch": 1, "token_rows": int(context.input_ids.shape[1])}
        except Exception:
            self.close()
            raise

    def _compile_controller(self):
        cuda, nvrtc = self._cuda, self._nvrtc
        capability = self._torch.cuda.get_device_capability()
        program = checked(nvrtc.nvrtcCreateProgram(CONTROLLER_SOURCE.encode(), b"native_bank_control.cu", 0, [], []), "create controller")
        options = [b"--std=c++14", b"--relocatable-device-code=true", ("--gpu-architecture=compute_" + str(capability[0]) + str(capability[1])).encode()]
        options += [("--include-path=" + name).encode() for name in self._development["include_paths"]]
        try:
            status = nvrtc.nvrtcCompileProgram(program, len(options), options)
            log = bytearray(checked(nvrtc.nvrtcGetProgramLogSize(program), "controller log size"))
            checked(nvrtc.nvrtcGetProgramLog(program, log), "controller log")
            if int(status[0]) != 0:
                raise RuntimeError(bytes(log).decode(errors="replace"))
            size = checked(nvrtc.nvrtcGetPTXSize(program), "controller PTX size")
            if size > 1024**2:
                raise ValueError("The bounded controller exceeds its code cap.")
            ptx = bytearray(size)
            checked(nvrtc.nvrtcGetPTX(program, ptx), "controller PTX")
        finally:
            checked(nvrtc.nvrtcDestroyProgram(program), "destroy controller program")
        state = checked(cuda.cuLinkCreate(0, [], []), "create controller linker")
        self._owners.set("link_state", lambda: checked(cuda.cuLinkDestroy(state), "destroy controller linker"))
        checked(cuda.cuLinkAddData(state, cuda.CUjitInputType.CU_JIT_INPUT_PTX, ptx, len(ptx), b"controller.ptx", 0, [], []), "link controller")
        checked(cuda.cuLinkAddFile(state, cuda.CUjitInputType.CU_JIT_INPUT_LIBRARY, self._development["device_runtime"].encode(), 0, [], []), "link device runtime")
        image, size = checked(cuda.cuLinkComplete(state), "complete controller link")
        if size > 8 * 1024**2:
            raise ValueError("The controller image exceeds its cap.")
        module = checked(cuda.cuModuleLoadData(image), "load controller")
        self._owners.set("guard_module", lambda: checked(cuda.cuModuleUnload(module), "unload controller"))
        names = ("initialize_bank", "select_components", "mark_executed", "store_native_bits", "advance_bank", "finish_bank")
        return {name: checked(cuda.cuModuleGetFunction(module, name.encode()), name) for name in names}

    def _capture(self, name, function, layer):
        if name == "attention":
            from experiments.pythia_compiler_study.cuda_reference import NativeMaskScalarAdapter
            adapter = NativeMaskScalarAdapter(self._model)
            with adapter:
                # The copied native attention graph retains these immutable
                # GPU scalars after the temporary method binding is restored.
                self._tensors.setdefault("native_mask_scalar_refs", []).extend(adapter.tensor_refs)
                result = self._capture_impl(name, function, layer)
            self._metadata.setdefault("native_scalar_adapters", []).append(adapter.metadata)
            return result
        return self._capture_impl(name, function, layer)

    def _capture_impl(self, name, function, layer):
        torch, cuda = self._torch, self._cuda
        graph = torch.cuda.CUDAGraph()
        self._graphs.append(graph)
        with torch.cuda.stream(self._stream), torch.inference_mode():
            warm = function()
            del warm
            torch.cuda.synchronize()
            graph.capture_begin()
            self._capture_active = True
            try:
                output = function()
                status, capture_id, raw, dependencies, count = checked(cuda.cuStreamGetCaptureInfo(cuda.CUstream(self._stream.cuda_stream)), "active native operator")
                if status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
                    raise RuntimeError("Native operator capture is not active.")
                clone = checked(cuda.cuGraphClone(raw), "clone original native operator")
                self._clones.append(clone)
            finally:
                graph.capture_end()
                self._capture_active = False
        self._capture_outputs.append(output)
        self._check_payload()
        self._metadata["captures"].append({"operator": name, "layer": layer, "nodes": inspect_nodes(cuda, clone),
                                           "capture_id": int(capture_id), "cloned_before_capture_end": True})
        return clone, output

    def _check_payload(self):
        storages = {}
        def visit(value):
            if isinstance(value, dict):
                for item in value.values():
                    visit(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    visit(item)
            elif hasattr(value, "untyped_storage"):
                storage = value.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        visit((self._tensors, self._capture_outputs))
        size = sum(storages.values())
        self._metadata["peak_explicit_owned_tensor_bytes"] = max(size, self._metadata.get("peak_explicit_owned_tensor_bytes", 0))
        self._metadata["explicit_payload_scope"] = "Visible static/returned capture tensors and IO buffers; graph-private intermediates and CUDA/library workspace require the full allocator/resource check."
        if size > 64 * 1024**2:
            raise MemoryError("The bounded prototype's explicit owned tensor payload exceeds64MiB.")

    def _kernel(self, graph, dependencies, name, values, types, threads=1, blocks=1):
        params = self._cuda.CUDA_KERNEL_NODE_PARAMS()
        params.func = self._functions[name]
        params.gridDimX, params.gridDimY, params.gridDimZ = blocks, 1, 1
        params.blockDimX, params.blockDimY, params.blockDimZ = threads, 1, 1
        params.kernelParams = (tuple(values), tuple(types))
        return checked(self._cuda.cuGraphAddKernelNode(graph, dependencies or None, len(dependencies), params), name)

    def _copy(self, graph, dependencies, source, target):
        from analyses.pythia_conditional_graph_smoke_v1 import add_copy
        return add_copy(self._cuda, graph, dependencies, source, target, self._driver_context)

    def _conditional(self, graph, dependencies, handle, kind):
        params = self._cuda.CUgraphNodeParams()
        params.type = self._cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
        params.conditional.handle, params.conditional.type = handle, kind
        params.conditional.size, params.conditional.ctx = 1, self._driver_context
        node = checked(self._cuda.cuGraphAddNode(graph, dependencies or None, len(dependencies), params), "conditional node")
        return node, params.conditional.phGraph_out[0]

    def _build_parent(self, attention, mlp, merge, readout):
        cuda, data = self._cuda, self._tensors
        ptr, uint, handle_type = ctypes.c_void_p, ctypes.c_uint, ctypes.c_ulonglong
        parent = checked(cuda.cuGraphCreate(0), "create bank parent")
        self._owners.set("parent_graph", lambda: checked(cuda.cuGraphDestroy(parent), "destroy bank parent"))
        handle = checked(cuda.cuGraphConditionalHandleCreate(parent, self._driver_context, 0, 0), "bank WHILE handle")
        initial = self._kernel(parent, [], "initialize_bank", (data["cursor"].data_ptr(), data["n"].data_ptr(), data["counts"].data_ptr(), self._layers, int(handle)), (ptr, ptr, ptr, uint, handle_type))
        loop, body = self._conditional(parent, [initial], handle, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE)
        previous = self._copy(body, [], self._context.embedding, data["residual"])
        for layer in range(self._layers):
            a_handle = checked(cuda.cuGraphConditionalHandleCreate(parent, self._driver_context, 0, 0), "attention IF handle")
            m_handle = checked(cuda.cuGraphConditionalHandleCreate(parent, self._driver_context, 0, 0), "MLP IF handle")
            previous = self._copy(body, [previous], self._context.donor_attention[layer], data["attention"])
            previous = self._copy(body, [previous], self._context.donor_mlp[layer], data["mlp"])
            selected = self._kernel(body, [previous], "select_components",
                (data["masks"].data_ptr(), data["cursor"].data_ptr(), data["force"].data_ptr(), self._layers*(self._heads+1), self._heads, layer,
                 data["head_mask"].data_ptr(), data["attention_keep"].data_ptr(), data["mlp_keep"].data_ptr(), int(a_handle), int(m_handle)),
                (ptr, ptr, ptr, uint, uint, uint, ptr, ptr, ptr, handle_type, handle_type))
            a_node, a_body = self._conditional(body, [selected], a_handle, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_IF)
            a_child = checked(cuda.cuGraphAddChildGraphNode(a_body, None, 0, attention[layer]), "native attention child")
            self._kernel(a_body, [a_child], "mark_executed", (data["counts"].data_ptr(), layer), (ptr, uint))
            m_node, m_body = self._conditional(body, [a_node], m_handle, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_IF)
            m_child = checked(cuda.cuGraphAddChildGraphNode(m_body, None, 0, mlp[layer]), "native MLP child")
            self._kernel(m_body, [m_child], "mark_executed", (data["counts"].data_ptr(), self._layers+layer), (ptr, uint))
            previous = checked(cuda.cuGraphAddChildGraphNode(body, [m_node], 1, merge), "native ordered merge")
        previous = checked(cuda.cuGraphAddChildGraphNode(body, [previous], 1, readout), "native fullT readout")
        _, logits, contrast = self._readout
        final_row = logits.data_ptr() + (self._context.input_ids.shape[1]-1) * self._model.config.vocab_size * logits.element_size()
        saved = self._kernel(body, [previous], "store_native_bits",
            (contrast.data_ptr(), final_row, data["output"].data_ptr(), data["cursor"].data_ptr(), self._capacity, self._model.config.vocab_size, int(self._return_logits)),
            (ptr, ptr, ptr, ptr, uint, uint, uint), threads=128,
            blocks=(self._model.config.vocab_size+127)//128 if self._return_logits else 1)
        self._kernel(body, [saved], "advance_bank", (data["cursor"].data_ptr(), data["n"].data_ptr(), int(handle)), (ptr, ptr, handle_type))
        self._kernel(parent, [loop], "finish_bank", (data["cursor"].data_ptr(), data["counts"].data_ptr(), data["output"].data_ptr(), self._tail, self._layers), (ptr, ptr, ptr, uint, uint), threads=32)
        self._executable = checked(cuda.cuGraphInstantiate(parent, 0), "instantiate native bank")
        self._owners.set("parent_exec", lambda: checked(cuda.cuGraphExecDestroy(self._executable), "destroy native bank executable"))

    def _validate(self):
        if self._model_identity(self._model) != self._initial_model or _context_stamp(self._context) != self._initial_context:
            raise RuntimeError("Native parameters/hooks or the immutable context changed.")

    def evaluate(self, masks=None, *, skip_excluded=True):
        if self._closed or self._metadata.get("requires_fresh_worker"):
            raise RuntimeError("The conditional bank is closed or requires a fresh worker.")
        if require_smoke_gate() != self._gate:
            raise FeatureGateUnavailable("The feature-gate evidence changed during the prototype lifetime.")
        values = self._masks if masks is None else validate_masks(masks, self._layers, self._heads)
        if len(values) > self._capacity:
            raise ValueError("A replay cannot exceed the initially allocated development-bank capacity.")
        self._validate()
        torch, cuda, data = self._torch, self._cuda, self._tensors
        with torch.inference_mode():
            data["masks"].zero_()
            data["masks"][:len(values)].copy_(torch.from_numpy(values))
            data["n"].fill_(len(values))
            data["force"].fill_(0 if skip_excluded else 1)
            data["output"].fill_(float("nan"))
            checked(cuda.cuGraphLaunch(self._executable, cuda.CUstream(torch.cuda.current_stream().cuda_stream)), "launch native bank")
            host = data["output"].cpu()
        self._validate()
        counts = host[self._tail:].view(torch.int32).tolist()
        expected_a, expected_m = expected_branch_counts(values, self._layers, self._heads, skip_excluded)
        result = {"mode": "conditional_native_IF_skips" if skip_excluded else "conditional_native_always_compute_then_donor",
                  "contrasts": host[:len(values)].double().tolist(), "candidate_count": len(values),
                  "candidate_iterations": counts[0], "attention_calls_by_layer": counts[1:1+self._layers],
                  "mlp_calls_by_layer": counts[1+self._layers:],
                  "branch_counts_match": counts == [len(values), *expected_a, *expected_m],
                  "readout_profile": self._metadata["readout_profile"],
                  "transport": {"bank_host_to_device_copies": 1, "result_device_to_host_copies": 1},
                  "scope": "Correctness/development only; same-controller control, no packed-readout comparison or performance claim."}
        if self._return_logits:
            result["logits"] = host[self._capacity:self._tail].reshape(self._capacity, self._model.config.vocab_size)[:len(values)]
        return result

    def _destroy_clones(self):
        while self._clones:
            checked(self._cuda.cuGraphDestroy(self._clones[-1]), "destroy native clone")
            self._clones.pop()

    def _reset_graphs(self):
        for graph in reversed(self._graphs):
            graph.reset()
        self._graphs.clear()

    def _clear_tensors(self):
        self._capture_outputs.clear()
        self._readout = None
        self._tensors.clear()

    @property
    def metadata(self):
        return json.loads(json.dumps(self._metadata))

    def close(self):
        if self._closed:
            return self.metadata
        if self._capture_active:
            self._metadata["requires_fresh_worker"] = True
            _QUARANTINE.append(self)
            return self.metadata
        try:
            if hasattr(self, "_torch"):
                self._torch.cuda.synchronize()
            closed = self._owners.close()
            self._metadata.update(cleanup_events=self._owners.events, cleanup_errors=self._owners.errors)
            if not closed:
                raise RuntimeError("Parent destruction failed; backing owners must remain live until process exit.")
            if hasattr(self, "_torch"):
                self._torch.cuda.synchronize()
                if hasattr(self, "_initial_model"):
                    self._metadata["state_restored"] = self._model_identity(self._model) == self._initial_model
                if hasattr(self, "_before"):
                    self._metadata.update(after_allocated_bytes=self._torch.cuda.memory_allocated(), before_allocated_bytes=self._before)
                    self._metadata["temporary_restoration_passed"] = self._metadata["after_allocated_bytes"] <= self._before + ALLOWANCE
            self._closed = True
            self._metadata["closed"] = True
            self._context = self._model = None
            if self._bootstrap is not None:
                self._bootstrap.__exit__(None, None, None)
                self._bootstrap = None
        except Exception as error:
            self._metadata.update(requires_fresh_worker=True, cleanup_failure={"type": type(error).__name__, "message": str(error)})
            _QUARANTINE.append(self)
        return self.metadata

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close()
        return False


def prepare(model, input_ids, donor_ids, labels, masks, **kwargs):
    """Gate before the prototype's own native anchor forwards or CUDA import."""
    require_smoke_gate()
    from .pythia_compiler_v1 import prepare as prepare_native
    context = prepare_native(model, input_ids, donor_ids, labels)
    return NativeConditionalBank(context, masks, **kwargs)
