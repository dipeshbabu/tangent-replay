"""Bounded original-HF CUDA-graph intervention prototype.

The caller owns the model while a context is alive. Inputs, donor tensors and
model parameters stay fixed. Only the static CUDA inclusion mask is updated.
Capture failures are explicit so the caller can record an eager fallback.
"""
from __future__ import annotations

import ast
import gc
import hashlib
import inspect
import operator
from pathlib import Path
import textwrap
import threading
import time
from types import MethodType


_WORKSPACE_LOCK = threading.RLock()
_ACTIVE_GRAPH_OWNERS = set()
_GRAPH_DEVICES = set()
_WORKSPACE_CLEANUP_PENDING = False


def register_graph_owner(device):
    with _WORKSPACE_LOCK:
        token = object()
        _ACTIVE_GRAPH_OWNERS.add(token)
        _GRAPH_DEVICES.add(device)
        return token


def release_graph_owner(token, isolated_worker):
    """Clear global scratch only under an explicit isolated-worker contract.

    The caller promises that no unrelated captured graph exists anywhere in
    this process. Tracked contexts may coexist. Clearing is deferred until all
    tracked graphs have been reset and their owned tensors released.
    """
    global _WORKSPACE_CLEANUP_PENDING
    started = time.perf_counter()
    with _WORKSPACE_LOCK:
        if token not in _ACTIVE_GRAPH_OWNERS:
            return {"requested": False, "cleared": False, "reason": "no_registered_graph_owner", "seconds": 0.0}
        _ACTIVE_GRAPH_OWNERS.remove(token)
        _WORKSPACE_CLEANUP_PENDING = _WORKSPACE_CLEANUP_PENDING or isolated_worker
        event = {"requested": bool(isolated_worker), "cleared": False,
                 "active_graph_contexts": len(_ACTIVE_GRAPH_OWNERS),
                 "isolation_contract": "No unrelated captured graphs in this process"}
        if _WORKSPACE_CLEANUP_PENDING and not _ACTIVE_GRAPH_OWNERS:
            import torch
            clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            event["available"] = callable(clear)
            if callable(clear):
                for device in _GRAPH_DEVICES:
                    torch.cuda.synchronize(device)
                clear()
                for device in _GRAPH_DEVICES:
                    torch.cuda.synchronize(device)
                event["cleared"] = True
            else:
                event["reason"] = "Pinned Torch exposes no cuBLAS workspace clearing API"
            _WORKSPACE_CLEANUP_PENDING = False
            _GRAPH_DEVICES.clear()
        else:
            event["deferred"] = bool(_WORKSPACE_CLEANUP_PENDING)
            if not _WORKSPACE_CLEANUP_PENDING:
                event["reason"] = "Caller-managed scratch; no isolated-worker cleanup requested"
        event["seconds"] = time.perf_counter() - started
        return event


class CudaReferenceUnavailable(RuntimeError):
    def __init__(self, stage, error, metadata):
        self.stage = stage
        self.metadata = dict(metadata)
        self.reason = {"type": type(error).__name__, "message": str(error)}
        super().__init__("Original-HF CUDA graph unavailable during " + stage + ": " + str(error))


def model_identity(model):
    return (
        tuple((name, id(value), value.data_ptr(), value._version, str(value.device), str(value.dtype))
              for name, value in model.named_parameters()),
        tuple((name, value.data_ptr(), None if value.is_inference() else value._version, str(value.device), str(value.dtype))
              for name, value in model.named_buffers()),
        tuple((id(module), tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
              for module in model.modules()),
        tuple((id(layer.attention), "_attn" in layer.attention.__dict__,
               id(layer.attention.__dict__.get("_attn")) if "_attn" in layer.attention.__dict__
               else id(type(layer.attention)._attn)) for layer in model.gpt_neox.layers),
    )


def capture_attention_function(original, mask_scalar):
    """Replace only the pinned eager scalar materialization in a copied AST."""
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    expected = ast.parse("mask_value = torch.tensor(mask_value, dtype=attn_scores.dtype).to(attn_scores.device)").body[0]
    target = ast.dump(expected, include_attributes=False)
    original_ast = ast.dump(tree, include_attributes=False)
    replacements = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and ast.dump(node, include_attributes=False) == target:
            node.value = ast.Name(id="_capture_preallocated_mask_scalar", ctx=ast.Load())
            replacements += 1
    if replacements != 1:
        raise ValueError("The native attention source does not contain the one declared scalar materialization.")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace["_capture_preallocated_mask_scalar"] = mask_scalar
    native_file = Path(inspect.getsourcefile(original))
    exec(compile(tree, str(native_file) + ":preallocated_mask_scalar", "exec"), namespace)
    adapted = namespace[original.__name__]
    provenance = {
        "name": "preallocated_eager_attention_mask_scalar",
        "replacement_count": replacements,
        "original_function_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "original_function_ast_sha256": hashlib.sha256(original_ast.encode()).hexdigest(),
        "adapted_function_ast_sha256": hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(),
        "native_module_file_sha256": hashlib.sha256(native_file.read_bytes()).hexdigest(),
        "change": "The CPU scalar construction and host-to-device copy are replaced by an identical CUDA scalar prepared before capture. All remaining native attention operations retain their order and shapes.",
    }
    return adapted, provenance


class NativeMaskScalarAdapter:
    """Temporarily reuse identical native eager mask scalars on CUDA.

    Scalar dtype/device follows each native QKV projection and the caller's
    autocast state at entry, which must remain fixed while the adapter is in
    use. Nested adapters restore the exact outer instance bindings. This class
    never clears process-global workspaces or changes model/math flags.
    """

    def __init__(self, model):
        self._model = model
        self._bindings = []
        self._scalars = {}
        self._entered = False
        self._closed = False
        self._metadata = {"applied": False, "temporary_bindings_restored": False,
                          "setup_seconds": None, "cleanup_seconds": None}

    @property
    def metadata(self):
        return dict(self._metadata)

    @property
    def tensor_refs(self):
        return tuple(self._scalars.values())

    def __enter__(self):
        import torch

        if self._entered or self._closed:
            raise RuntimeError("Create a new scalar-adapter context for each use.")
        self._entered = True
        started = time.perf_counter()
        try:
            if self._model.config._attn_implementation != "eager":
                self._metadata["reason"] = "The selected backend does not use eager attention._attn"
                self._metadata["setup_seconds"] = time.perf_counter() - started
                return self
            adaptations = []
            functions = {}
            created = reused = 0
            for layer in self._model.gpt_neox.layers:
                attention = layer.attention
                current = attention._attn.__func__
                original = getattr(current, "_native_mask_scalar_original", current)
                if original.__module__ != "transformers.models.gpt_neox.modeling_gpt_neox":
                    raise ValueError("The scalar adapter requires the pinned original HF attention function.")
                weight = attention.query_key_value.weight
                if weight.device.type != "cuda":
                    raise ValueError("The native scalar adapter requires CUDA attention projections.")
                dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else weight.dtype
                key = (dtype, weight.device)
                if key not in self._scalars:
                    inherited = getattr(current, "_native_mask_scalar_tensor", None)
                    if inherited is not None and inherited.dtype == dtype and inherited.device == weight.device:
                        self._scalars[key] = inherited
                        reused += 1
                    else:
                        self._scalars[key] = torch.tensor(torch.finfo(dtype).min, dtype=dtype).to(weight.device)
                        created += 1
                function_key = (original, key)
                if function_key not in functions:
                    adapted, provenance = capture_attention_function(original, self._scalars[key])
                    adapted._native_mask_scalar_original = original
                    adapted._native_mask_scalar_tensor = self._scalars[key]
                    functions[function_key] = adapted
                    adaptations.append(provenance)
                previous = attention.__dict__.get("_attn")
                self._bindings.append((attention, "_attn" in attention.__dict__, previous))
                attention._attn = MethodType(functions[function_key], attention)
            self._metadata.update(adaptations[0], applied=True, adapted_instances=len(self._bindings),
                                  source_adaptations=adaptations, scalar_count=len(self._scalars),
                                  created_scalars=created, reused_outer_scalars=reused,
                                  scalars=[{"dtype": str(dtype), "device": str(device)} for dtype, device in self._scalars])
            for _, device in self._scalars:
                torch.cuda.synchronize(device)
            self._metadata["setup_seconds"] = time.perf_counter() - started
            return self
        except Exception:
            self.close()
            raise

    def close(self):
        if self._closed:
            return self.metadata
        started = time.perf_counter()
        for attention, had_override, previous in reversed(self._bindings):
            if had_override:
                attention._attn = previous
            else:
                del attention._attn
        self._bindings.clear()
        if self._scalars:
            import torch
            for device in {device for _, device in self._scalars}:
                torch.cuda.synchronize(device)
        self._scalars.clear()
        self._model = None
        gc.collect()
        self._closed = True
        self._metadata["temporary_bindings_restored"] = True
        self._metadata["cleanup_seconds"] = time.perf_counter() - started
        return self.metadata

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


class NativeCudaReference:
    """Capture one original batch-one native program for a fixed input pair."""

    def __init__(self, model, record, warmup=3, prepared=None, pack_readout=False, isolated_worker=False):
        import torch

        started = time.perf_counter()
        self._model = model
        self._device = None
        self._graph = self._stream = None
        self._readout_graph = None
        self._input_ids = self._donor_ids = self._static_mask = None
        self._static_logits = self._static_contrast = None
        self._static_state = None
        self._head_packet = self._readout_logits = self._readout_contrasts = None
        self._pack_readout = bool(pack_readout)
        self._capture_mask_scalars = ()
        self._scalar_adapter = None
        self._workspace_token = None
        self._isolated_worker = bool(isolated_worker)
        self._donor_heads = {}
        self._donor_mlps = {}
        self._handles = []
        self._clean_logits = None
        self._closed = False
        self._identity = None
        self._donor_identity = None
        self._metadata = {"implementation": "original_hf_cuda_graph_preallocated_mask", "status": "preparing",
                          "preparation_seconds": None, "warmup_seconds": None,
                          "capture_adapter_seconds": None,
                          "capture_seconds": None, "anchor_check_seconds": None,
                          "setup_seconds": None, "cleanup_seconds": None,
                          "evaluation_calls": 0, "graph_replays": 0}
        self._metadata["isolated_worker"] = self._isolated_worker
        self._metadata["pack_readout"] = self._pack_readout
        self._metadata["independent_reference"] = not self._pack_readout
        if self._pack_readout:
            self._metadata["implementation"] = "original_hf_core_graph_native_t_packed_readout"
        stage = "validation"
        try:
            warmup = operator.index(warmup)
            if warmup < 0:
                raise ValueError("Warm-up forward count must be nonnegative.")
            parameters = tuple(model.parameters())
            if not parameters or any(value.device.type != "cuda" or value.dtype != torch.float32
                                     for value in parameters):
                raise ValueError("The prototype requires resident CUDA FP32 model parameters.")
            self._device = parameters[0].device
            if any(value.device != self._device for value in parameters):
                raise ValueError("The prototype requires one CUDA device.")
            if any(module.training for module in model.modules()) or not model.config.use_parallel_residual:
                raise ValueError("Deterministic original parallel-residual evaluation is required.")
            if torch.is_autocast_enabled():
                raise ValueError("The declared FP32 capture requires caller autocast to be disabled.")
            self._workspace_token = register_graph_owner(self._device)
            recipient = tuple(map(int, record["input_ids"]))
            donor = tuple(map(int, record["donor_input_ids"]))
            self._labels = tuple(map(int, record["labels"]))
            if not recipient or len(recipient) != len(donor) or len(self._labels) != 2:
                raise ValueError("An aligned nonempty input pair and two answer labels are required.")
            if min(self._labels) < 0 or max(self._labels) >= model.config.vocab_size:
                raise ValueError("An answer label is outside the native vocabulary.")
            self._layers = len(model.gpt_neox.layers)
            self._heads = model.config.num_attention_heads
            self._width = model.config.hidden_size // self._heads
            if model.config.hidden_size % self._heads:
                raise ValueError("The native hidden width must partition into whole heads.")
            self._nodes = self._layers * (self._heads + 1)
            self._metadata.update(input_ids=list(recipient), donor_input_ids=list(donor),
                                  labels=list(self._labels), token_length=len(recipient),
                                  warmup_forward_calls=warmup, original_batch=1,
                                  vocabulary_rows=model.config.vocab_size,
                                  attention_kernel=model.config._attn_implementation,
                                  matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                                  cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
                                  precision="FP32", gpu=torch.cuda.get_device_name(self._device))
            stage = "preparation"
            phase = time.perf_counter()
            self._input_ids = torch.tensor([recipient], dtype=torch.long, device=self._device)
            self._donor_ids = torch.tensor([donor], dtype=torch.long, device=self._device)
            self._static_mask = torch.ones((self._layers, self._heads + 1), dtype=torch.bool, device=self._device)
            if self._pack_readout:
                self._head_packet = torch.zeros((1, len(recipient), model.config.hidden_size),
                                                dtype=torch.float32, device=self._device)
            if prepared is None:
                self._capture_donor()
                with torch.inference_mode():
                    self._clean_logits = model(self._input_ids, use_cache=False).logits[0, -1].detach().cpu().clone()
            else:
                if (prepared.model is not model or tuple(prepared.labels) != self._labels
                        or not torch.equal(prepared.input_ids, self._input_ids)
                        or not torch.equal(prepared.donor_ids, self._donor_ids)):
                    raise ValueError("The supplied native captures have different model, input or label identities.")
                if len(prepared.donor_heads) != self._layers or len(prepared.donor_mlp) != self._layers:
                    raise ValueError("The supplied native captures omit a declared component.")
                expected_shape = (1, len(recipient), model.config.hidden_size)
                for tensor in (*prepared.donor_heads, *prepared.donor_mlp):
                    if tuple(tensor.shape) != expected_shape or tensor.device != self._device or tensor.dtype != torch.float32:
                        raise ValueError("The supplied native donor tensors have incompatible shapes, devices or precision.")
                if tuple(prepared.clean_logits.shape) != (1, model.config.vocab_size):
                    raise ValueError("The supplied clean readout does not cover the native vocabulary.")
                self._donor_heads = dict(enumerate(prepared.donor_heads))
                self._donor_mlps = dict(enumerate(prepared.donor_mlp))
                self._clean_logits = prepared.clean_logits[0].detach().cpu().clone()
            self._metadata["captures_supplied"] = prepared is not None
            self._metadata["preparation_native_forward_calls"] = 0 if prepared is not None else 2
            self._donor_identity = self._captured_tensor_identity()
            torch.cuda.synchronize(self._device)
            self._metadata["preparation_seconds"] = time.perf_counter() - phase

            stage = "warmup"
            phase = time.perf_counter()
            self._install_interventions()
            self._stream = torch.cuda.Stream(device=self._device)
            self._stream.wait_stream(torch.cuda.current_stream(self._device))
            with torch.cuda.stream(self._stream), torch.inference_mode():
                for _ in range(warmup):
                    output = model(self._input_ids, use_cache=False)
                    del output
            torch.cuda.current_stream(self._device).wait_stream(self._stream)
            torch.cuda.synchronize(self._device)
            self._static_state = None
            gc.collect()
            self._metadata["warmup_seconds"] = time.perf_counter() - phase

            stage = "capture_adapter"
            phase = time.perf_counter()
            self._install_attention_scalar_adapter()
            torch.cuda.synchronize(self._device)
            self._metadata["capture_adapter_seconds"] = time.perf_counter() - phase

            stage = "capture"
            phase = time.perf_counter()
            self._graph = torch.cuda.CUDAGraph()
            caller_stream = torch.cuda.current_stream(self._device)
            try:
                with torch.cuda.graph(self._graph, stream=self._stream), torch.inference_mode():
                    if self._pack_readout:
                        output = model.gpt_neox(self._input_ids, use_cache=False)
                        self._static_state = output.last_hidden_state[0, -1]
                    else:
                        output = model(self._input_ids, use_cache=False)
                        self._static_logits = output.logits[0, -1]
                        first, second = self._labels
                        self._static_contrast = self._static_logits[first] - self._static_logits[second]
                del output
            finally:
                torch.cuda.set_stream(caller_stream)
                self._remove_hooks()
                self._restore_attention_bindings()
            torch.cuda.synchronize(self._device)
            self._metadata["core_or_full_capture_seconds"] = time.perf_counter() - phase
            self._metadata["readout_capture_seconds"] = 0.0
            if self._pack_readout:
                head_started = time.perf_counter()
                self._readout_graph = torch.cuda.CUDAGraph()
                caller_stream = torch.cuda.current_stream(self._device)
                try:
                    with torch.cuda.graph(self._readout_graph, stream=self._stream), torch.inference_mode():
                        self._readout_logits = model.embed_out(self._head_packet).float()[0]
                        first, second = self._labels
                        self._readout_contrasts = self._readout_logits[:, first] - self._readout_logits[:, second]
                finally:
                    torch.cuda.set_stream(caller_stream)
                torch.cuda.synchronize(self._device)
                self._metadata["readout_capture_seconds"] = time.perf_counter() - head_started
            self._metadata["capture_seconds"] = time.perf_counter() - phase

            stage = "anchor_check"
            phase = time.perf_counter()
            self._graph.replay()
            if self._pack_readout:
                self._head_packet.copy_(self._static_state.reshape(1, 1, -1).expand_as(self._head_packet))
                self._readout_graph.replay()
            torch.cuda.synchronize(self._device)
            anchor = (self._readout_logits if self._pack_readout else self._static_logits).detach().cpu()
            expected = self._clean_logits.expand_as(anchor) if self._pack_readout else self._clean_logits
            exact_values = torch.equal(anchor, expected)
            exact_bits = torch.equal(anchor.view(torch.int32), expected.view(torch.int32))
            if not exact_bits:
                maximum = float((anchor.double() - expected.double()).abs().max())
                raise ArithmeticError("The all-retained CUDA graph differs from original eager FP32 bits; maximum absolute error=" + str(maximum))
            self._metadata["anchor_check_seconds"] = time.perf_counter() - phase
            self._metadata["all_retained_anchor_bitwise_equal"] = True
            self._metadata["all_retained_anchor_exact_value_equal"] = exact_values
            self._metadata["anchor_full_forward_replays"] = int(not self._pack_readout)
            self._metadata["anchor_core_replays"] = int(self._pack_readout)
            self._metadata["anchor_readout_replays"] = int(self._pack_readout)
            self._identity = model_identity(model)
            self._metadata["setup_seconds"] = time.perf_counter() - started
            self._metadata["status"] = "captured"
        except Exception as error:
            self._metadata["setup_seconds"] = time.perf_counter() - started
            self._metadata["status"] = "unavailable"
            self._metadata["failure_stage"] = stage
            try:
                self.close()
            except Exception as cleanup_error:
                self._metadata["cleanup_error"] = {"type": type(cleanup_error).__name__, "message": str(cleanup_error)}
            raise CudaReferenceUnavailable(stage, error, self._metadata) from error

    def _remove_hooks(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _install_attention_scalar_adapter(self):
        self._scalar_adapter = NativeMaskScalarAdapter(self._model)
        self._scalar_adapter.__enter__()
        self._capture_mask_scalars = self._scalar_adapter.tensor_refs
        self._metadata["capture_adapter"] = self._scalar_adapter.metadata

    def _restore_attention_bindings(self):
        if self._scalar_adapter is not None:
            self._metadata["capture_adapter"] = self._scalar_adapter.close()

    def _capture_donor(self):
        import torch

        def heads(index):
            def capture(module, args):
                self._donor_heads[index] = args[0].detach().clone()
            return capture

        def mlp(index):
            def capture(module, args, output):
                self._donor_mlps[index] = output.detach().clone()
            return capture

        try:
            for index, layer in enumerate(self._model.gpt_neox.layers):
                self._handles.append(layer.attention.dense.register_forward_pre_hook(heads(index)))
                self._handles.append(layer.mlp.register_forward_hook(mlp(index)))
            with torch.inference_mode():
                self._model(self._donor_ids, use_cache=False)
        finally:
            self._remove_hooks()

    def _install_interventions(self):
        import torch

        def heads(index):
            selector = self._static_mask[index, :self._heads].reshape(1, 1, self._heads, 1)
            donor = self._donor_heads[index].reshape(1, -1, self._heads, self._width)

            def replace(module, args):
                current = args[0]
                shaped = current.reshape(1, -1, self._heads, self._width)
                return (torch.where(selector, shaped, donor).reshape_as(current), *args[1:])
            return replace

        def mlp(index):
            selector = self._static_mask[index, self._heads]
            donor = self._donor_mlps[index]

            def replace(module, args, output):
                return torch.where(selector, output, donor)
            return replace

        for index, layer in enumerate(self._model.gpt_neox.layers):
            self._handles.append(layer.attention.dense.register_forward_pre_hook(heads(index)))
            self._handles.append(layer.mlp.register_forward_hook(mlp(index)))
        if not self._pack_readout:
            def capture_final_state(module, args, output):
                self._static_state = output[0, -1]
            self._handles.append(self._model.gpt_neox.final_layer_norm.register_forward_hook(capture_final_state))

    def _captured_tensor_identity(self):
        return tuple((kind, index, tensor.data_ptr(), None if tensor.is_inference() else tensor._version, tuple(tensor.shape),
                      str(tensor.device), str(tensor.dtype))
                     for kind, values in (("heads", self._donor_heads), ("mlp", self._donor_mlps))
                     for index, tensor in values.items())

    @property
    def metadata(self):
        return dict(self._metadata)

    def evaluate(self, masks, return_logits=False, return_hidden=False):
        import numpy as np
        import torch

        if self._closed:
            raise RuntimeError("The native CUDA reference context is closed.")
        if model_identity(self._model) != self._identity:
            raise RuntimeError("The model changed after CUDA capture. Create a new context.")
        if self._captured_tensor_identity() != self._donor_identity:
            raise RuntimeError("The native donor captures changed after CUDA capture.")
        torch.cuda.synchronize(self._device)
        started = time.perf_counter()
        input_masks_cuda = isinstance(masks, torch.Tensor) and masks.device.type == "cuda"
        if isinstance(masks, torch.Tensor):
            masks = masks.detach().cpu().numpy()
        masks = np.asarray(masks)
        if masks.ndim == 1 and masks.size:
            masks = masks.reshape(1, -1)
        if masks.size == 0:
            masks = masks.reshape(0, self._nodes)
        if masks.ndim != 2 or masks.shape[1] != self._nodes or not np.all((masks == 0) | (masks == 1)):
            raise ValueError("Each mask must contain one binary bit per head and MLP.")
        masks = np.ascontiguousarray(masks, dtype=bool)
        unique, inverse = np.unique(masks, axis=0, return_inverse=True)
        count = len(unique)
        length = self._input_ids.shape[1]
        hidden_width = self._model.config.hidden_size
        vocabulary = self._clean_logits.numel()
        logit_start, logit_end = 1, 1 + (vocabulary if return_logits else 0)
        hidden_start, hidden_end = logit_end, logit_end + (hidden_width if return_hidden else 0)
        head_calls = (count + length - 1) // length if self._pack_readout else count
        with torch.cuda.stream(self._stream), torch.inference_mode():
            if count:
                # One bank upload. Every subsequent mask update is CUDA-to-CUDA.
                mask_bank = torch.from_numpy(unique.reshape(count, self._layers, self._heads + 1)).to(self._device)
                delivery = torch.empty((count, hidden_end), dtype=torch.float32, device=self._device)
                states = torch.empty((count, hidden_width), dtype=torch.float32, device=self._device) if self._pack_readout else None
                for index in range(count):
                    self._static_mask.copy_(mask_bank[index])
                    self._graph.replay()
                    if self._pack_readout:
                        states[index].copy_(self._static_state)
                    else:
                        delivery[index, 0].copy_(self._static_contrast)
                        if return_logits:
                            delivery[index, logit_start:logit_end].copy_(self._static_logits)
                        if return_hidden:
                            delivery[index, hidden_start:hidden_end].copy_(self._static_state)
                if self._pack_readout:
                    for start in range(0, count, length):
                        end = min(start + length, count)
                        rows = end - start
                        self._head_packet.zero_()
                        self._head_packet[0, :rows].copy_(states[start:end])
                        self._readout_graph.replay()
                        delivery[start:end, 0].copy_(self._readout_contrasts[:rows])
                        if return_logits:
                            delivery[start:end, logit_start:logit_end].copy_(self._readout_logits[:rows])
                        if return_hidden:
                            delivery[start:end, hidden_start:hidden_end].copy_(states[start:end])
                # One deferred output packet contains every requested result.
                delivered = delivery.detach().cpu()
            else:
                delivered = torch.empty((0, hidden_end), dtype=torch.float32)
        torch.cuda.synchronize(self._device)
        ordered = delivered[torch.from_numpy(inverse)]
        result = {
            "contrasts": ordered[:, 0].double().tolist(), "full_logits": self._clean_logits.clone(),
            "candidate_count": len(masks), "unique_programs": count, "graph_replays": count,
            "mode": "native_graph_packed" if self._pack_readout else "native_graph", "candidate_batch": 1,
            "independent_reference": not self._pack_readout, "pack_readout": self._pack_readout,
            "counters": {"attention_program_layers": count * self._layers,
                         "mlp_token_rows": count * self._layers * length,
                         "native_core_forward_calls": count,
                         "native_full_forward_calls": 0 if self._pack_readout else count,
                         "native_readout_calls": head_calls,
                         "native_readout_rows": head_calls * length,
                         "readout_padding_rows": head_calls * length - count if self._pack_readout else 0,
                         "mask_bank_uploads": int(count > 0), "bulk_output_deliveries": int(count > 0)},
            "input_mask_bank_was_cuda": input_masks_cuda,
            "implementation": self._metadata["implementation"],
        }
        if return_logits:
            result["logits"] = ordered[:, logit_start:logit_end]
        if return_hidden:
            result["final_query_states"] = ordered[:, hidden_start:hidden_end]
        result["seconds"] = time.perf_counter() - started
        self._metadata["evaluation_calls"] += 1
        self._metadata["graph_replays"] += count
        return result

    def close(self):
        import torch

        if self._closed:
            return self.metadata
        started = time.perf_counter()
        errors = []
        self._remove_hooks()
        self._restore_attention_bindings()
        if self._device is not None:
            try:
                torch.cuda.synchronize(self._device)
            except Exception as error:
                errors.append(str(error))
        try:
            for graph in (self._graph, self._readout_graph):
                if graph is not None:
                    graph.reset()
        except Exception as error:
            errors.append(str(error))
        self._graph = self._readout_graph = self._stream = None
        self._static_logits = self._static_contrast = self._static_mask = None
        self._static_state = None
        self._head_packet = self._readout_logits = self._readout_contrasts = None
        self._capture_mask_scalars = ()
        self._scalar_adapter = None
        self._input_ids = self._donor_ids = None
        self._clean_logits = None
        self._donor_heads.clear()
        self._donor_mlps.clear()
        self._model = None
        gc.collect()
        if self._device is not None:
            try:
                torch.cuda.synchronize(self._device)
            except Exception as error:
                errors.append(str(error))
        self._closed = True
        if not errors:
            try:
                self._metadata["workspace_cleanup"] = release_graph_owner(self._workspace_token, self._isolated_worker)
            except Exception as error:
                errors.append(str(error))
        else:
            self._metadata["workspace_cleanup"] = {"requested": self._isolated_worker, "cleared": False,
                                                   "deferred": True,
                                                   "reason": "Graph quiescence/reset failed; isolated worker must be discarded"}
        self._workspace_token = None
        self._metadata["cleanup_seconds"] = time.perf_counter() - started
        self._metadata["closed"] = True
        if errors:
            raise RuntimeError("Native CUDA graph cleanup failed: " + " | ".join(errors))
        return self.metadata

    def __enter__(self):
        if self._closed:
            raise RuntimeError("The native CUDA reference context is closed.")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False
