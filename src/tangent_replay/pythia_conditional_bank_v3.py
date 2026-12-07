"""Prospective410M bounds for the unchanged packed-readout conditional bank.

This separate version preserves v1. Native full-T final normalization is run for
every candidate; its final row is copied into a native T-row readout packet.
The strongest control captures the original intervened GPT-NeoX core once.
Conditional GPU graphs are established functionality, not a novelty claim.
"""
from __future__ import annotations

import ctypes
import json

import numpy as np

from . import pythia_conditional_bank_v1 as v1


PROFILES = ("whole_core", "component_full", "if_skips")
_QUARANTINE = v1._QUARANTINE
_BASE_CONTROLLER = v1.CONTROLLER_SOURCE.replace("j<2*layers", "j<2*layers+2")
CONTROLLER_SOURCE = _BASE_CONTROLLER + r"""
extern "C" __global__ void select_whole_mask(const unsigned char *bank,
 const unsigned int *cursor,unsigned int nodes,unsigned char *active) {
 if(blockIdx.x==0&&threadIdx.x==0)
  for(unsigned int j=0;j<nodes;++j) active[j]=bank[(*cursor)*nodes+j];
}
extern "C" __global__ void collect_normalized(const unsigned int *state,
 unsigned int *packet,const unsigned int *cursor,const unsigned int *n,
 unsigned int rows,unsigned int width,cudaGraphConditionalHandle flush) {
 unsigned int j=blockIdx.x*blockDim.x+threadIdx.x,slot=*cursor%rows;
 if(j<width) packet[slot*width+j]=state[j];
 if(*cursor+1==*n)
  for(unsigned int k=j;k<(rows-slot-1)*width;k+=gridDim.x*blockDim.x)
   packet[(slot+1)*width+k]=0u;
 if(j==0)cudaGraphSetConditional(flush,(slot+1==rows||*cursor+1==*n)?1u:0u);
}
extern "C" __global__ void store_packet_bits(const unsigned int *contrast,
 const unsigned int *logits,unsigned int *output,const unsigned int *cursor,
 unsigned int rows,unsigned int capacity,unsigned int vocabulary,unsigned int save_logits) {
 unsigned int j=blockIdx.x*blockDim.x+threadIdx.x,count=*cursor%rows+1,start=*cursor-*cursor%rows;
 if(j<count)output[start+j]=contrast[j];
 if(save_logits&&j<count*vocabulary)
  output[capacity+(start+j/vocabulary)*vocabulary+j%vocabulary]=logits[j];
}
"""


class OriginalCoreCaptureUnavailable(RuntimeError):
    def __init__(self, message, metadata):
        self.metadata = metadata
        super().__init__(message)


def validate_masks(masks, layers, heads):
    values = np.asarray(masks)
    if values.ndim != 2 or not 1 <= len(values) <= 1024 or values.shape[1] != layers * (heads + 1):
        raise ValueError("The prospective v2 bank requires1..1024 masks with native node geometry.")
    if values.dtype != bool and (not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values)
                                 or not np.isfinite(values).all() or not np.all((values == 0) | (values == 1))):
        raise ValueError("Native node masks must be finite and binary.")
    return np.ascontiguousarray(values, dtype=bool)


def packet_ranges(candidate_count, token_rows):
    if type(candidate_count) is not int or type(token_rows) is not int or min(candidate_count, token_rows) < 1:
        raise ValueError("Positive candidate and native token counts are required.")
    return tuple((start, min(start+token_rows, candidate_count)) for start in range(0, candidate_count, token_rows))


class NativeConditionalBank(v1.NativeConditionalBank):
    def __init__(self, context, masks, *, profile="whole_core", return_logits=True, isolated_worker=False):
        self._gate = v1.require_smoke_gate()
        if profile not in PROFILES:
            raise ValueError("Choose the declared whole_core, component_full or if_skips profile.")
        self._profile = profile
        self._closed = self._capture_active = False
        self._owners = v1.Owners()
        self._clones, self._graphs, self._capture_outputs, self._tensors = [], [], [], {}
        self._readout = self._bootstrap = None
        self._metadata = {"implementation": "native_conditional_bank_packed_v3_410m_bounds", "profile": profile,
                          "closed": False, "requires_fresh_worker": False, "feature_gate": self._gate,
                          "captures": [], "cleanup_events": [], "cleanup_errors": [],
                          "readout_profile": "Full native T-row normalization per candidate; nativeT-row full-vocabulary readout packets",
                          "scope": "Prospective410M qualification; original-core control mandatory; no inherited numerical or performance claim."}
        self._context, self._model = context, context.model
        self._layers, self._heads = self._model.config.num_hidden_layers, self._model.config.num_attention_heads
        self._masks = validate_masks(masks, self._layers, self._heads)
        self._capacity, self._return_logits = len(self._masks), bool(return_logits)
        if return_logits and self._capacity > 64:
            raise ValueError("Full-vector qualification is bounded to64 masks; larger declared development banks return contrasts.")
        if not (1 <= self._layers <= 24 and 1 <= self._heads <= 16 and self._model.config.hidden_size <= 1024
                and self._model.config.vocab_size <= 50304 and context.input_ids.shape[1] <= 96):
            raise ValueError("V3 admits constructed/410M-sized native geometry only for prospective qualification.")
        try:
            from analyses import continue_pythia_virtual_readout_v1 as repair
            self._development = v1.development_inputs()
            self._bootstrap = repair.scoped_worker_bootstrap({"cuda_python": repair.base.dependency_identity(), "pywin32": repair.pywin32_identity()})
            self._bootstrap.__enter__()
            import torch
            from cuda import cuda, nvrtc
            from experiments.pythia_compiler_study.cuda_reference import model_identity, register_graph_owner, release_graph_owner
            self._torch, self._cuda, self._nvrtc, self._model_identity = torch, cuda, nvrtc, model_identity
            if (str(torch.__version__) != "2.6.0+cu124" or torch.version.cuda != "12.4"
                    or not self._model.config.use_parallel_residual or self._model.config._attn_implementation != "eager"
                    or any(module.training for module in self._model.modules())
                    or any(value.dtype != torch.float32 or value.device != context.embedding.device for value in self._model.parameters())
                    or context.embedding.device.type != "cuda" or context.embedding.device.index not in (None, 0)
                    or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
                    or torch.get_float32_matmul_precision() != "highest"):
                raise ValueError("The unchanged deterministic native CUDA0 FP32 profile is required.")
            if (context.embedding.dtype != torch.float32 or not context.embedding.is_contiguous()
                    or any(value.dtype != torch.float32 or not value.is_contiguous()
                           for value in (*context.donor_attention, *context.donor_mlp))):
                raise ValueError("Native copy operands require contiguous original FP32 token rows.")
            self._driver_context, anchor = v1.torch_current_context(torch, cuda)
            self._tensors["context_anchor"] = anchor
            if torch.cuda.get_device_name() != self._gate["environment"]["gpu"] or list(torch.cuda.get_device_capability()) != self._gate["environment"]["capability"]:
                raise v1.FeatureGateUnavailable("The tiny gate did not admit this GPU.")
            self._initial_model, self._initial_context = model_identity(self._model), v1._context_stamp(context)
            torch.cuda.synchronize()
            self._before = torch.cuda.memory_allocated()
            token = register_graph_owner(anchor.device)
            self._owners.set("workspace_token", lambda: self._metadata.update(workspace_cleanup=release_graph_owner(token, isolated_worker)))
            self._owners.set("captured_tensors", self._clear_tensors)
            self._owners.set("torch_graph", self._reset_graphs)
            self._owners.set("primitive_clone", self._destroy_clones)
            self._stream = torch.cuda.Stream()
            with torch.inference_mode():
                template, vocabulary = context.embedding, self._model.config.vocab_size
                self._tensors.update(normalized=torch.zeros_like(template), packet=torch.zeros_like(template),
                    masks=torch.empty((self._capacity, self._layers*(self._heads+1)), device=anchor.device, dtype=torch.bool),
                    whole_mask=torch.ones(self._layers*(self._heads+1), device=anchor.device, dtype=torch.bool),
                    cursor=torch.zeros(1, device=anchor.device, dtype=torch.int32), n=torch.zeros(1, device=anchor.device, dtype=torch.int32),
                    force=torch.zeros(1, device=anchor.device, dtype=torch.int32),
                    counts=torch.zeros(2*self._layers+2, device=anchor.device, dtype=torch.int32))
                if profile != "whole_core":
                    self._tensors.update(residual=template.clone(), attention=torch.zeros_like(template), mlp=torch.zeros_like(template),
                        head_mask=torch.ones(self._heads, device=anchor.device, dtype=torch.bool),
                        attention_keep=torch.ones(1, device=anchor.device, dtype=torch.bool), mlp_keep=torch.ones(1, device=anchor.device, dtype=torch.bool))
                self._tail = self._capacity + (self._capacity*vocabulary if return_logits else 0)
                self._tensors["output"] = torch.empty(self._tail+1+2*self._layers+2, device=anchor.device, dtype=torch.float32)
            self._check_payload()
            self._functions = self._compile_controller()
            if profile == "whole_core":
                try:
                    core = self._capture_original_core()
                except Exception as error:
                    self._metadata["original_core_capture_unavailable"] = {"type": type(error).__name__, "message": str(error)}
                    raise
                attention = mlp = merge = normalization = None
            else:
                core = None
                attention, mlp, merge, normalization = self._capture_components()
            def readout():
                scores = self._model.embed_out(self._tensors["packet"])
                first, second = context.labels
                contrasts = scores[0, :, first] - scores[0, :, second]
                return scores, contrasts
            head, result = self._capture("packed_native_readout", readout, None)
            if tuple(result[0].stride()) != (context.input_ids.shape[1]*vocabulary, vocabulary, 1) or not result[1].is_contiguous():
                raise ValueError("The native vocabulary packet does not have the declared contiguous layout.")
            self._readout = (None, result[0], result[1])
            self._build_parent_v2(core, attention, mlp, merge, normalization, head)
            self._validate()
            self._metadata.update(candidate_capacity=self._capacity,
                                  native_geometry={"candidate_batch": 1, "token_rows": int(context.input_ids.shape[1])})
        except Exception as error:
            self.close()
            if profile == "whole_core":
                raise OriginalCoreCaptureUnavailable(str(error), self.metadata) from error
            raise

    def _compile_controller(self):
        cuda, nvrtc = self._cuda, self._nvrtc
        capability = self._torch.cuda.get_device_capability()
        program = v1.checked(nvrtc.nvrtcCreateProgram(CONTROLLER_SOURCE.encode(), b"native_bank_packed.cu", 0, [], []), "create packed controller")
        options = [b"--std=c++14", b"--relocatable-device-code=true", ("--gpu-architecture=compute_"+str(capability[0])+str(capability[1])).encode()]
        options += [("--include-path="+name).encode() for name in self._development["include_paths"]]
        try:
            status = nvrtc.nvrtcCompileProgram(program, len(options), options)
            log = bytearray(v1.checked(nvrtc.nvrtcGetProgramLogSize(program), "log size"))
            v1.checked(nvrtc.nvrtcGetProgramLog(program, log), "compiler log")
            if int(status[0]) != 0:
                raise RuntimeError(bytes(log).decode(errors="replace"))
            size = v1.checked(nvrtc.nvrtcGetPTXSize(program), "PTX size")
            if size > 1024**2:
                raise ValueError("Packed controller exceeds its code bound.")
            ptx = bytearray(size)
            v1.checked(nvrtc.nvrtcGetPTX(program, ptx), "packed controller PTX")
        finally:
            v1.checked(nvrtc.nvrtcDestroyProgram(program), "destroy compiler program")
        state = v1.checked(cuda.cuLinkCreate(0, [], []), "create linker")
        self._owners.set("link_state", lambda: v1.checked(cuda.cuLinkDestroy(state), "destroy linker"))
        v1.checked(cuda.cuLinkAddData(state, cuda.CUjitInputType.CU_JIT_INPUT_PTX, ptx, len(ptx), b"packed.ptx", 0, [], []), "link PTX")
        v1.checked(cuda.cuLinkAddFile(state, cuda.CUjitInputType.CU_JIT_INPUT_LIBRARY, self._development["device_runtime"].encode(), 0, [], []), "link device runtime")
        image, size = v1.checked(cuda.cuLinkComplete(state), "complete link")
        if size > 8*1024**2:
            raise ValueError("Packed controller image exceeds its bound.")
        module = v1.checked(cuda.cuModuleLoadData(image), "load packed controller")
        self._owners.set("guard_module", lambda: v1.checked(cuda.cuModuleUnload(module), "unload packed controller"))
        names = ("initialize_bank", "select_components", "mark_executed", "advance_bank", "finish_bank",
                 "select_whole_mask", "collect_normalized", "store_packet_bits")
        return {name: v1.checked(cuda.cuModuleGetFunction(module, name.encode()), name) for name in names}

    def _capture_original_core(self):
        from experiments.pythia_compiler_study.cuda_reference import NativeMaskScalarAdapter
        torch, context, heads = self._torch, self._context, self._heads
        handles = []
        adapter = NativeMaskScalarAdapter(self._model)
        try:
            for layer, block in enumerate(self._model.gpt_neox.layers):
                def patch_heads(module, args, layer=layer):
                    value = args[0]
                    keep = self._tensors["whole_mask"][layer*(heads+1):layer*(heads+1)+heads].reshape(1, 1, heads, 1)
                    selected = torch.where(keep, value.reshape(1, value.shape[1], heads, -1),
                                           context.donor_heads[layer].reshape(1, value.shape[1], heads, -1))
                    return (selected.reshape_as(value),)
                def patch_mlp(module, args, value, layer=layer):
                    keep = self._tensors["whole_mask"][layer*(heads+1)+heads].reshape(1, 1, 1)
                    return torch.where(keep, value, context.donor_mlp[layer])
                handles.append(block.attention.dense.register_forward_pre_hook(patch_heads))
                handles.append(block.mlp.register_forward_hook(patch_mlp))
            with adapter:
                self._tensors.setdefault("native_mask_scalar_refs", []).extend(adapter.tensor_refs)
                def original_core():
                    value = self._model.gpt_neox(inputs_embeds=context.embedding, position_ids=context.position_ids,
                        cache_position=context.cache_position, use_cache=False, output_attentions=False,
                        output_hidden_states=False, return_dict=True).last_hidden_state
                    self._tensors["normalized"].copy_(value)
                    return value
                graph, _ = self._capture_impl("original_intervened_model_core", original_core, None)
            self._metadata["original_core_scalar_adapter"] = adapter.metadata
            return graph
        finally:
            for handle in reversed(handles):
                handle.remove()

    def _capture_components(self):
        from .pythia_canonical_compiler_v1 import _preprojection, _project
        torch, context = self._torch, self._context
        attention, mlp = [], []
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
        def norm_op():
            value = self._model.gpt_neox.final_layer_norm(self._tensors["residual"])
            self._tensors["normalized"].copy_(value)
            return value
        normalization, _ = self._capture("native_full_T_normalization", norm_op, None)
        return attention, mlp, merge, normalization

    def _build_parent_v2(self, core, attention, mlp, merge, normalization, readout):
        cuda, data = self._cuda, self._tensors
        ptr, uint, handle_type = ctypes.c_void_p, ctypes.c_uint, ctypes.c_ulonglong
        length, width, vocabulary = self._context.embedding.shape[1], self._model.config.hidden_size, self._model.config.vocab_size
        parent = v1.checked(cuda.cuGraphCreate(0), "create packed parent")
        self._owners.set("parent_graph", lambda: v1.checked(cuda.cuGraphDestroy(parent), "destroy packed parent"))
        loop_handle = v1.checked(cuda.cuGraphConditionalHandleCreate(parent, self._driver_context, 0, 0), "WHILE handle")
        initial = self._kernel(parent, [], "initialize_bank", (data["cursor"].data_ptr(), data["n"].data_ptr(), data["counts"].data_ptr(), self._layers, int(loop_handle)), (ptr, ptr, ptr, uint, handle_type))
        loop, body = self._conditional(parent, [initial], loop_handle, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE)
        if core is not None:
            selected = self._kernel(body, [], "select_whole_mask", (data["masks"].data_ptr(), data["cursor"].data_ptr(), self._layers*(self._heads+1), data["whole_mask"].data_ptr()), (ptr, ptr, uint, ptr))
            native = v1.checked(cuda.cuGraphAddChildGraphNode(body, [selected], 1, core), "original whole-core child")
            previous = self._kernel(body, [native], "mark_executed", (data["counts"].data_ptr(), 2*self._layers), (ptr, uint))
        else:
            previous = self._copy(body, [], self._context.embedding, data["residual"])
            for layer in range(self._layers):
                ah = v1.checked(cuda.cuGraphConditionalHandleCreate(parent, self._driver_context, 0, 0), "attention handle")
                mh = v1.checked(cuda.cuGraphConditionalHandleCreate(parent, self._driver_context, 0, 0), "MLP handle")
                previous = self._copy(body, [previous], self._context.donor_attention[layer], data["attention"])
                previous = self._copy(body, [previous], self._context.donor_mlp[layer], data["mlp"])
                selected = self._kernel(body, [previous], "select_components", (data["masks"].data_ptr(), data["cursor"].data_ptr(), data["force"].data_ptr(), self._layers*(self._heads+1), self._heads, layer, data["head_mask"].data_ptr(), data["attention_keep"].data_ptr(), data["mlp_keep"].data_ptr(), int(ah), int(mh)), (ptr, ptr, ptr, uint, uint, uint, ptr, ptr, ptr, handle_type, handle_type))
                an, ab = self._conditional(body, [selected], ah, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_IF)
                child = v1.checked(cuda.cuGraphAddChildGraphNode(ab, None, 0, attention[layer]), "attention child")
                self._kernel(ab, [child], "mark_executed", (data["counts"].data_ptr(), layer), (ptr, uint))
                mn, mb = self._conditional(body, [an], mh, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_IF)
                child = v1.checked(cuda.cuGraphAddChildGraphNode(mb, None, 0, mlp[layer]), "MLP child")
                self._kernel(mb, [child], "mark_executed", (data["counts"].data_ptr(), self._layers+layer), (ptr, uint))
                previous = v1.checked(cuda.cuGraphAddChildGraphNode(body, [mn], 1, merge), "ordered merge")
            previous = v1.checked(cuda.cuGraphAddChildGraphNode(body, [previous], 1, normalization), "fullT normalization")
        flush = v1.checked(cuda.cuGraphConditionalHandleCreate(parent, self._driver_context, 0, 0), "readout flush handle")
        final_state = data["normalized"].data_ptr()+(length-1)*width*4
        collected = self._kernel(body, [previous], "collect_normalized", (final_state, data["packet"].data_ptr(), data["cursor"].data_ptr(), data["n"].data_ptr(), length, width, int(flush)), (ptr, ptr, ptr, ptr, uint, uint, handle_type), threads=128, blocks=(width+127)//128)
        read_node, read_body = self._conditional(body, [collected], flush, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_IF)
        child = v1.checked(cuda.cuGraphAddChildGraphNode(read_body, None, 0, readout), "native T-row vocabulary projection")
        marked = self._kernel(read_body, [child], "mark_executed", (data["counts"].data_ptr(), 2*self._layers+1), (ptr, uint))
        _, scores, contrasts = self._readout
        self._kernel(read_body, [marked], "store_packet_bits", (contrasts.data_ptr(), scores.data_ptr(), data["output"].data_ptr(), data["cursor"].data_ptr(), length, self._capacity, vocabulary, int(self._return_logits)), (ptr, ptr, ptr, ptr, uint, uint, uint, uint), threads=128, blocks=(length*vocabulary+127)//128 if self._return_logits else 1)
        self._kernel(body, [read_node], "advance_bank", (data["cursor"].data_ptr(), data["n"].data_ptr(), int(loop_handle)), (ptr, ptr, handle_type))
        self._kernel(parent, [loop], "finish_bank", (data["cursor"].data_ptr(), data["counts"].data_ptr(), data["output"].data_ptr(), self._tail, self._layers), (ptr, ptr, ptr, uint, uint), threads=64)
        self._executable = v1.checked(cuda.cuGraphInstantiate(parent, 0), "instantiate packed bank")
        self._owners.set("parent_exec", lambda: v1.checked(cuda.cuGraphExecDestroy(self._executable), "destroy packed executable"))

    def evaluate(self, masks=None):
        if self._closed or self._metadata.get("requires_fresh_worker"):
            raise RuntimeError("The conditional v2 bank is closed or requires a fresh worker.")
        if v1.require_smoke_gate() != self._gate:
            raise v1.FeatureGateUnavailable("The feature gate changed.")
        values = self._masks if masks is None else validate_masks(masks, self._layers, self._heads)
        if len(values) > self._capacity:
            raise ValueError("Replay exceeds its prospective allocated capacity.")
        self._validate()
        torch, data = self._torch, self._tensors
        with torch.inference_mode():
            data["masks"].zero_()
            data["masks"][:len(values)].copy_(torch.from_numpy(values))
            data["n"].fill_(len(values))
            data["force"].fill_(self._profile == "component_full")
            data["output"].fill_(float("nan"))
            v1.checked(self._cuda.cuGraphLaunch(self._executable, self._cuda.CUstream(torch.cuda.current_stream().cuda_stream)), "launch packed bank")
            host = data["output"].cpu()
        self._validate()
        actual = host[self._tail:].view(torch.int32).tolist()
        raw_a, raw_m = actual[1:1+self._layers], actual[1+self._layers:1+2*self._layers]
        core_calls, head_calls = actual[-2:]
        if self._profile == "whole_core":
            attention = mlp = [core_calls]*self._layers
            component_correct = core_calls == len(values) and not any(raw_a+raw_m)
        else:
            shaped = values.reshape(-1, self._layers, self._heads+1)
            expected_a = shaped[:, :, :self._heads].any(-1).sum(0).tolist() if self._profile == "if_skips" else [len(values)]*self._layers
            expected_m = shaped[:, :, self._heads].sum(0).tolist() if self._profile == "if_skips" else [len(values)]*self._layers
            attention, mlp = raw_a, raw_m
            component_correct = raw_a == expected_a and raw_m == expected_m and core_calls == 0
        length = self._context.input_ids.shape[1]
        result = {"mode": self._profile, "candidate_count": len(values), "candidate_iterations": actual[0],
                  "contrasts": host[:len(values)].double().tolist(), "attention_calls_by_layer": attention,
                  "mlp_calls_by_layer": mlp, "whole_core_calls": core_calls, "readout_calls": head_calls,
                  "branch_counts_match": bool(component_correct and actual[0] == len(values) and head_calls == len(packet_ranges(len(values), int(length)))),
                  "component_counter_scope": "Derived from original-core executions" if self._profile == "whole_core" else "Measured inside each IF body",
                  "readout_profile": self._metadata["readout_profile"],
                  "transport": {"bank_host_to_device_copies": 1, "result_device_to_host_copies": 1},
                  "scope": "Prospective development only; original-core control is required, no performance or population claim."}
        if self._return_logits:
            result["logits"] = host[self._capacity:self._tail].reshape(self._capacity, self._model.config.vocab_size)[:len(values)]
        return result
