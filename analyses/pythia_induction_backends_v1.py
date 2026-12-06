"""Explicitly owned resident backends for the prospective induction study.

Importing this adapter does not import Torch or a CUDA binary. Caller clocks
include prepare, evaluation, selected-circuit validation and close. Lazy native
operator captures are completed during prepare, before warm chunk timers.
"""
from __future__ import annotations

import gc
import json
import time

import numpy as np


METHODS = ("native_graph_packed", "packed_graph_shared", "conditional_whole_core", "conditional_if")
CHUNKS = (64, 256, 1024)


def checked_masks(masks, layers, heads, capacity):
    values = np.asarray(masks)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if (values.ndim != 2 or values.shape[1] != layers * (heads + 1)
            or not 1 <= len(values) <= capacity or not np.all((values == 0) | (values == 1))):
        raise ValueError("A nonempty binary mask bank within the declared native capacity is required.")
    return np.ascontiguousarray(values, dtype=bool)


def prime_native_operators(context, torch):
    """Front-load all fixed native operator captures into method setup S.

    These setup-only operands are not scored proposal candidates. Every engine
    call preserves [1,64,D]. Native warmup/capture/replay/cloning and temporary
    cleanup are charged by the enclosing preparation clock.
    """
    engine, model, template = context.operator_engine, context.model, context.embedding
    if tuple(template.shape) != (1, 64, model.config.hidden_size):
        raise ValueError("Induction operator setup requires the fixed original [1,64,D] geometry.")
    engine.validate(context)
    started = time.perf_counter()
    before = engine.metadata
    keep = torch.ones(model.config.num_attention_heads, device=template.device, dtype=torch.bool)
    declared = []
    with torch.inference_mode():
        for layer in range(model.config.num_hidden_layers):
            vectors = engine.preprojection(layer, template)
            projected = engine.project(layer, vectors, keep)
            mlp = engine.mlp(layer, template)
            declared.extend((("preprojection", layer), ("project", layer), ("mlp", layer)))
            vectors = projected = mlp = None
        normalized = engine.normalize(template)
        scores = engine.readout(normalized)
        declared.extend((("normalize", None), ("readout", None)))
        normalized = scores = None
    keep = None
    gc.collect()
    torch.cuda.synchronize(template.device)
    engine.validate(context)
    after = engine.metadata
    actual = {(entry["operator"], entry["layer"]) for entry in after["captures"]}
    if not set(declared).issubset(actual):
        raise RuntimeError("A declared native operator was still lazy after setup.")
    return {"policy": "Capture every native preprojection/project/MLP layer plus final normalization/readout before warm chunk timing",
            "native_operand_shape": list(template.shape), "setup_operator_calls": len(declared),
            "setup_only_proposal_candidates_scored": 0, "seconds": time.perf_counter() - started,
            "captures_before": before["graph_captures"], "captures_after": after["graph_captures"],
            "all_declared_operator_keys_captured": True, "after": after}


class OwnedExecutor:
    def __init__(self, model, record, method, initial_masks, chunk):
        if method not in METHODS or chunk not in CHUNKS:
            raise ValueError("Use one declared backend family and chunk64/256/1024.")
        if len(record["input_ids"]) != 64 or len(record["donor_input_ids"]) != 64:
            raise ValueError("The frozen induction inputs require64 aligned native token rows.")
        self.model, self.record, self.method, self.chunk = model, record, method, int(chunk)
        self.layers, self.heads = model.config.num_hidden_layers, model.config.num_attention_heads
        self.initial_masks = checked_masks(initial_masks, self.layers, self.heads, chunk)
        if len(self.initial_masks) != chunk:
            raise ValueError("Controller capacity must be allocated from the actual first complete declared chunk.")
        self.context = self.controller = None
        self._closed = self._prepared = False
        self._metadata = {"method": method, "chunk": chunk, "prepared": False, "closed": False,
                          "setup_policy": "Common native initialization I is caller-owned; every method-specific anchor/capture/prime cost is in S",
                          "qualification": "DEV full-vector qualification is required before the TEST seal; no inherited T64 admission"}

    @property
    def config(self):
        return {"family": self.method, "chunk": self.chunk,
                "batch": 128 if self.method == "packed_graph_shared" else 1}

    @property
    def metadata(self):
        return json.loads(json.dumps(self._metadata))

    def prepare(self):
        if self._closed or self._prepared:
            raise RuntimeError("Prepare exactly once on an open owned executor.")
        import torch
        from experiments.pythia_compiler_study import execution
        started = time.perf_counter()
        try:
            if self.method.startswith("conditional_"):
                from routing_aware_atos.pythia_compiler_v1 import prepare
                from routing_aware_atos.pythia_conditional_bank_v3 import NativeConditionalBank
                self.context = prepare(self.model, self.record["input_ids"], self.record["donor_input_ids"], self.record["labels"])
                profile = "whole_core" if self.method == "conditional_whole_core" else "if_skips"
                self.controller = NativeConditionalBank(self.context, self.initial_masks, profile=profile,
                                                        return_logits=False, isolated_worker=True)
                self._metadata["native_setup"] = self.controller.metadata
                self._metadata["eager_setup_kind"] = "All controller/core/component/readout captures are constructed before warm timing"
            else:
                self.context = execution.prepare_context(self.model, self.record, self.method)
                if self.method == "packed_graph_shared":
                    self._metadata["operator_capture_prewarm"] = prime_native_operators(self.context, torch)
                else:
                    self._metadata["native_setup"] = self.context.native_executor.metadata
                    self._metadata["eager_setup_kind"] = "Frozen original native core and packed readout captures completed by constructor"
            gc.collect()
            torch.cuda.synchronize()
            self._prepared = True
            self._metadata.update(prepared=True, setup_seconds=time.perf_counter() - started)
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note("Owned backend rollback also failed: " + str(cleanup_error))
            raise
        return self

    def _admit(self, masks):
        if self._closed or not self._prepared:
            raise RuntimeError("A live prepared backend is required.")
        return checked_masks(masks, self.layers, self.heads, self.chunk)

    def evaluate(self, masks, return_logits=False):
        values = self._admit(masks)
        if self.controller is not None:
            if return_logits:
                if len(values) != 1:
                    raise ValueError("Full-vector conditional validation uses one selected mask on the existing controller.")
                return self.selected(values)
            return self.controller.evaluate(values)
        from experiments.pythia_compiler_study import execution
        return execution.evaluate(self.context, values, mode=self.method, batch=self.config["batch"], return_logits=return_logits)

    def selected(self, mask):
        values = self._admit(mask)
        if len(values) != 1:
            raise ValueError("Selected-circuit full-vocabulary validation requires exactly one winner.")
        if self.controller is not None:
            from routing_aware_atos.pythia_selected_native_logits_v1 import evaluate_selected
            return evaluate_selected(self.controller, values)
        result = self.evaluate(values, return_logits=True)
        logits = result.get("logits")
        if logits is None or tuple(logits.shape) != (1, self.model.config.vocab_size):
            raise RuntimeError("A selected backend must provide the complete native vocabulary for unrestricted argmax.")
        result["native_full_vocabulary"] = True
        return result

    evaluate_selected = selected

    def close(self):
        if self._closed:
            return self.metadata
        started = time.perf_counter()
        details = {}
        if self.controller is not None:
            details["controller"] = self.controller.close()
            if not details["controller"].get("closed") or details["controller"].get("requires_fresh_worker"):
                self._metadata.update(close=details, requires_fresh_worker=True)
                raise RuntimeError("The conditional controller could not release its owned resources.")
            self.controller = None
        if self.context is not None:
            from experiments.pythia_compiler_study import execution
            details["context"] = execution.close_context(self.context)
            self.context = None
        gc.collect()
        self._closed = True
        self._metadata.update(closed=True, close=details, close_seconds=time.perf_counter()-started)
        return self.metadata
