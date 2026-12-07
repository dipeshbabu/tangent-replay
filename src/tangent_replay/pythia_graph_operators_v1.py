"""Lazy CUDA graphs for the fixed-geometry native Pythia operators.

This backend changes launch scheduling, not operator algebra. Native one-
candidate, full-token inputs remain mandatory. FP32 agreement still requires
qualification for the model, device, and operator profile being measured.

The caller serializes access to the model and includes preparation, lazy
captures, output clones, and close in complete request cost. Outputs own their
storage. Graphs have separate private pools because their replay order depends
on the intervention bank; no capture-order assumption is imposed on callers.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext
import gc
import operator
import threading
import time

import torch

from experiments.pythia_compiler_study.cuda_reference import (
    NativeMaskScalarAdapter, model_identity, register_graph_owner,
    release_graph_owner,
)
from . import pythia_canonical_compiler_v1 as native
from . import pythia_compiler_v1 as baseline


def _tensor_identity(value):
    if value is None:
        return None
    return (id(value), value.data_ptr(), None if value.is_inference() else value._version,
            tuple(value.shape), tuple(value.stride()), str(value.device), str(value.dtype))


def _context_identity(context):
    values = (context.input_ids, context.donor_ids, context.embedding,
              context.clean_logits, context.position_ids, context.cache_position,
              context.causal_mask, *context.position_embeddings,
              *context.donor_heads, *context.donor_attention, *context.donor_mlp)
    return (id(context), id(context.model), tuple(context.labels), context.first_difference,
            tuple(_tensor_identity(value) for value in values))


def _native_attention_identity(model):
    """Accept only the original function or its recognized scalar adapter."""
    entries = []
    for block in model.gpt_neox.layers:
        function = block.attention._attn.__func__
        original = getattr(function, "_native_mask_scalar_original", function)
        if original.__module__ != "transformers.models.gpt_neox.modeling_gpt_neox":
            raise ValueError("The graph engine requires original native eager attention.")
        if function is not original:
            scalar = getattr(function, "_native_mask_scalar_tensor", None)
            weight = block.attention.query_key_value.weight
            if scalar is None or scalar.dtype != weight.dtype or scalar.device != weight.device:
                raise ValueError("An active scalar adapter has incompatible dtype or device.")
        entries.append((id(block.attention), id(original)))
    return tuple(entries)


def _model_identity(model):
    # The public identity's final field stores temporary _attn bound-method IDs.
    # Equivalent nested scalar adapters may legitimately change those IDs.
    return model_identity(model)[:3] + (_native_attention_identity(model),
                                      tuple(module.training for module in model.modules()))


def _precision_profile():
    return (torch.is_autocast_enabled(), bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32), torch.get_float32_matmul_precision())


class GraphOperatorEngine:
    """Own lazy native operator captures for one fixed prepared Context.

    Model parameters, hooks, native inputs, donors, and precision settings must
    remain fixed. ``validate`` checks tensor identities and available mutation
    versions; inference tensors have no version counter, so callers must not
    modify their contents. Multiple engines may share one model sequentially.
    No engine keeps temporary attention bindings installed between captures.
    """

    def __init__(self, context, *, warmup=1, isolated_worker=False):
        started = time.perf_counter()
        self.context = context
        self._closed = False
        self._graphs = {}
        self._scalar_refs = []
        self._scalar_templates = None
        self._lock = threading.RLock()
        self._workspace_token = None
        self._stream = None
        self._device = None
        self._isolated_worker = bool(isolated_worker)
        self._metadata = {
            "implementation": "native_fixed_geometry_lazy_operator_graphs_v1",
            "status": "preparing", "closed": False, "setup_seconds": None,
            "preparation_seconds": 0.0, "native_anchor_forward_calls": 0,
            "warmup_seconds": 0.0, "capture_seconds": 0.0,
            "scalar_adapter_seconds": 0.0, "cleanup_seconds": None,
            "graph_replays": 0, "output_clones": 0, "validation_calls": 0,
            "graph_captures": 0, "capture_setup_seconds": 0.0,
            "peak_owned_static_tensor_bytes": 0,
            "pre_capture_cleanup_seconds": None, "pre_capture_cleanup_calls": 0,
            "operator_calls": {}, "captures": [], "isolated_worker": self._isolated_worker,
            "graph_memory_pools": "Separate private pool per native operator capture",
            "output_lifetime": "Owned contiguous clone; never aliases a graph static output",
            "timing_scope": "Setup/capture clocks synchronized; replay clocks belong to the caller's complete request",
        }
        try:
            self._warmup = operator.index(warmup)
            if self._warmup < 1:
                raise ValueError("At least one warm-up call is required per captured operator.")
            model = context.model
            parameters = tuple(model.parameters())
            if not parameters or any(value.device.type != "cuda" or value.dtype != torch.float32
                                     for value in parameters):
                raise ValueError("The graph engine requires resident CUDA FP32 parameters.")
            self._device = parameters[0].device
            if any(value.device != self._device for value in parameters):
                raise ValueError("All parameters must reside on one CUDA device.")
            if any(module.training for module in model.modules()) or not model.config.use_parallel_residual:
                raise ValueError("Deterministic parallel-residual evaluation is required.")
            if model.config._attn_implementation != "eager":
                raise ValueError("The graph engine currently qualifies eager native attention only.")
            self._profile = _precision_profile()
            if self._profile[:3] != (False, False, False) or self._profile[3] != "highest":
                raise ValueError("Disable autocast and TF32 and select highest FP32 matmul precision.")
            self._shape = (1, int(context.input_ids.shape[1]), int(model.config.hidden_size))
            self._heads = int(model.config.num_attention_heads)
            self._layers = len(model.gpt_neox.layers)
            self._validate_input(context.embedding)
            if tuple(context.input_ids.shape) != self._shape[:2]:
                raise ValueError("The prepared input must have one complete original sequence.")
            self._identity = _model_identity(model)
            self._context_stamp = _context_identity(context)
            self._workspace_token = register_graph_owner(self._device)
            cleanup_started = time.perf_counter()
            # torch.cuda.graph.__enter__ repeats these global operations on
            # every capture. Perform them once, then use the public low-level
            # capture API for each independent native operator graph.
            torch.cuda.synchronize(self._device)
            gc.collect()
            with torch.cuda.device(self._device):
                torch.cuda.empty_cache()
            self._metadata["pre_capture_cleanup_seconds"] = time.perf_counter() - cleanup_started
            self._metadata["pre_capture_cleanup_calls"] = 1
            self._stream = torch.cuda.Stream(device=self._device)
            self._metadata.update(
                status="ready", shape=list(self._shape), input_stride=list(context.embedding.stride()),
                dtype="torch.float32", device=str(self._device), warmup_calls_per_capture=self._warmup,
                maximum_graph_count=3 * self._layers + 2,
                scalar_adapter_scope="Only warmup/capture; current outer bindings restored immediately",
                numerical_contract="Original native operators and physical shapes; exact FP32 equality must be measured",
                setup_seconds=time.perf_counter() - started,
            )
        except Exception:
            self.close()
            raise

    @classmethod
    def prepare(cls, model, input_ids, donor_ids, labels, *, warmup=1, isolated_worker=False):
        """Prepare native clean/donor anchors once, then create an engine."""
        device = next(model.parameters()).device
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        context = baseline.prepare(model, input_ids, donor_ids, labels)
        torch.cuda.synchronize(device)
        preparation = time.perf_counter() - started
        engine = cls(context, warmup=warmup, isolated_worker=isolated_worker)
        engine._metadata["preparation_seconds"] = preparation
        engine._metadata["native_anchor_forward_calls"] = 2
        engine._metadata["setup_seconds"] += preparation
        return engine

    def _validate_input(self, value):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != self._shape:
            raise ValueError("Each native operator requires the original [1,T,D] shape.")
        if value.device != self._device or value.dtype != torch.float32 or not value.is_contiguous():
            raise ValueError("Native operator inputs must be contiguous resident CUDA FP32 tensors.")

    def validate(self, context=None):
        """Check the fixed execution profile at complete request boundaries."""
        if self._closed:
            raise RuntimeError("The graph operator engine is closed.")
        if context is not None and context is not self.context:
            raise ValueError("The graph operator engine belongs to a different prepared Context.")
        if _precision_profile() != self._profile:
            raise RuntimeError("The declared FP32 execution profile changed after preparation.")
        if _model_identity(self.context.model) != self._identity:
            raise RuntimeError("The model parameters, buffers, modules, or hooks changed after preparation.")
        if _context_identity(self.context) != self._context_stamp:
            raise RuntimeError("The prepared context identity changed after preparation.")
        self._metadata["validation_calls"] += 1
        return True

    def _layer(self, value):
        layer = operator.index(value)
        if not 0 <= layer < self._layers:
            raise ValueError("A native operator layer is outside the model.")
        return layer

    def _apply(self, kind, layer, value, mask=None):
        model = self.context.model
        if kind == "preprojection":
            return native._preprojection(self.context, model.gpt_neox.layers[layer], value)
        if kind == "project":
            return native._project(self.context, model.gpt_neox.layers[layer], value, mask, layer)
        if kind == "mlp":
            block = model.gpt_neox.layers[layer]
            return block.mlp(block.post_attention_layernorm(value))
        if kind == "normalize":
            return model.gpt_neox.final_layer_norm(value)
        if kind == "readout":
            return model.embed_out(value)
        raise ValueError("Unknown native graph operator.")

    @contextmanager
    def _capture_attention_binding(self, layer):
        """Prepare the public adapter once; scope each later native binding."""
        if self._scalar_templates is None:
            adapter = NativeMaskScalarAdapter(self.context.model)
            with adapter:
                self._scalar_refs.extend(adapter.tensor_refs)
                self._scalar_templates = tuple(block.attention._attn
                                               for block in self.context.model.gpt_neox.layers)
            self._metadata["scalar_adapter"] = adapter.metadata
            self._metadata["scalar_adapter_seconds"] += (
                adapter.metadata.get("setup_seconds", 0.0) or 0.0) + (
                adapter.metadata.get("cleanup_seconds", 0.0) or 0.0)
        attention = self.context.model.gpt_neox.layers[layer].attention
        had_override = "_attn" in attention.__dict__
        previous = attention.__dict__.get("_attn")
        attention._attn = self._scalar_templates[layer]
        try:
            yield
        finally:
            if had_override:
                attention._attn = previous
            else:
                del attention._attn

    def _capture(self, kind, layer, value, mask):
        """Capture after a synchronized side-stream warmup; restore all bindings."""
        self.validate()
        started = time.perf_counter()
        graph = torch.cuda.CUDAGraph()
        static_input = torch.empty_like(value, memory_format=torch.contiguous_format)
        static_mask = torch.empty(self._heads, dtype=torch.bool, device=self._device) if mask is not None else None
        static_input.copy_(value)
        if static_mask is not None:
            static_mask.copy_(mask)
        torch.cuda.synchronize(self._device)
        record = {"operator": kind, "layer": layer, "warmup_calls": self._warmup,
                  "input_shape": list(static_input.shape), "input_stride": list(static_input.stride())}
        try:
            binding = self._capture_attention_binding(layer) if kind == "preprojection" else nullcontext()
            with binding:
                warm_started = time.perf_counter()
                self._stream.wait_stream(torch.cuda.current_stream(self._device))
                with torch.cuda.stream(self._stream), torch.inference_mode():
                    for _ in range(self._warmup):
                        warm_output = self._apply(kind, layer, static_input, static_mask)
                        del warm_output
                torch.cuda.synchronize(self._device)
                record["warmup_seconds"] = time.perf_counter() - warm_started
                capture_started = time.perf_counter()
                # Independent pools permit arbitrary sequential operator replay order.
                with torch.cuda.stream(self._stream), torch.inference_mode():
                    graph.capture_begin(capture_error_mode="global")
                    try:
                        static_output = self._apply(kind, layer, static_input, static_mask)
                    except BaseException as error:
                        try:
                            graph.capture_end()
                        except Exception as cleanup_error:
                            error.add_note("CUDA capture_end also failed: " + str(cleanup_error))
                        raise
                    else:
                        graph.capture_end()
                torch.cuda.synchronize(self._device)
                record["capture_seconds"] = time.perf_counter() - capture_started
                record["output_shape"] = list(static_output.shape)
                slot = {"graph": graph, "input": static_input, "mask": static_mask, "output": static_output}
                self._graphs[(kind, layer)] = slot
        except Exception:
            # A failed capture is never registered as a usable operator.
            torch.cuda.synchronize(self._device)
            graph.reset()
            raise
        record["complete_setup_seconds"] = time.perf_counter() - started
        self._metadata["warmup_seconds"] += record["warmup_seconds"]
        self._metadata["capture_seconds"] += record["capture_seconds"]
        self._metadata["capture_setup_seconds"] += record["complete_setup_seconds"]
        self._metadata["graph_captures"] += 1
        self._metadata["captures"].append(record)
        self._metadata["peak_owned_static_tensor_bytes"] = max(
            self._metadata["peak_owned_static_tensor_bytes"], self.metadata["owned_static_tensor_bytes"])
        return slot

    def _call(self, kind, layer, value, mask=None):
        with self._lock, torch.inference_mode():
            if self._closed:
                raise RuntimeError("The graph operator engine is closed.")
            if _precision_profile() != self._profile:
                raise RuntimeError("The declared FP32 execution profile changed after preparation.")
            self._validate_input(value)
            if mask is not None:
                mask = torch.as_tensor(mask, dtype=torch.bool, device=self._device)
                if tuple(mask.shape) != (self._heads,):
                    raise ValueError("The projection mask must have one bit per native head.")
            slot = self._graphs.get((kind, layer))
            if slot is None:
                slot = self._capture(kind, layer, value, mask)
            slot["input"].copy_(value)
            if mask is not None:
                slot["mask"].copy_(mask)
            slot["graph"].replay()
            output = slot["output"].clone(memory_format=torch.contiguous_format)
            self._metadata["graph_replays"] += 1
            self._metadata["output_clones"] += 1
            calls = self._metadata["operator_calls"]
            calls[kind] = calls.get(kind, 0) + 1
            return output

    def preprojection(self, layer, residual):
        return self._call("preprojection", self._layer(layer), residual)

    def project(self, layer, vectors, mask):
        return self._call("project", self._layer(layer), vectors, mask)

    def mlp(self, layer, packet):
        return self._call("mlp", self._layer(layer), packet)

    def normalize(self, fullT):
        return self._call("normalize", None, fullT)

    def readout(self, fullT):
        return self._call("readout", None, fullT)

    @property
    def metadata(self):
        result = copy.deepcopy(self._metadata)
        storages = {}
        for slot in self._graphs.values():
            for name in ("input", "mask", "output"):
                value = slot[name]
                if value is not None:
                    storage = value.untyped_storage()
                    storages[storage.data_ptr()] = storage.nbytes()
        for value in self._scalar_refs:
            storage = value.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        result["graph_count"] = len(self._graphs)
        result["owned_static_tensor_bytes"] = sum(storages.values())
        result["static_memory_scope"] = "Live static inputs, masks, outputs, and mask scalars; excludes private-pool intermediates, allocator reserves, context anchors, returned clones, and cuBLAS workspaces"
        return result

    def close(self):
        if self._closed:
            return self.metadata
        started = time.perf_counter()
        errors = []
        if self._device is not None:
            try:
                torch.cuda.synchronize(self._device)
            except Exception as error:
                errors.append(str(error))
        for slot in self._graphs.values():
            try:
                slot["graph"].reset()
            except Exception as error:
                errors.append(str(error))
        slot = None
        # Caller-owned returned clones are independent of these static tensors.
        self._graphs.clear()
        self._scalar_refs.clear()
        self._scalar_templates = None
        self._stream = None
        self.context = None
        gc.collect()
        if self._device is not None:
            try:
                torch.cuda.synchronize(self._device)
            except Exception as error:
                errors.append(str(error))
        if not errors and self._workspace_token is not None:
            try:
                self._metadata["workspace_cleanup"] = release_graph_owner(
                    self._workspace_token, self._isolated_worker)
            except Exception as error:
                errors.append(str(error))
        elif errors:
            self._metadata["workspace_cleanup"] = {
                "requested": self._isolated_worker, "cleared": False, "deferred": True,
                "reason": "Graph quiescence/reset failed; discard the isolated worker",
            }
        self._workspace_token = None
        self._closed = True
        self._metadata.update(closed=True, status="closed", cleanup_seconds=time.perf_counter() - started)
        if errors:
            raise RuntimeError("Native graph operator cleanup failed: " + " | ".join(errors))
        return self.metadata

    def __enter__(self):
        self.validate()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


def prepare(model, input_ids, donor_ids, labels, *, warmup=1, isolated_worker=False):
    return GraphOperatorEngine.prepare(model, input_ids, donor_ids, labels,
                                       warmup=warmup, isolated_worker=isolated_worker)
