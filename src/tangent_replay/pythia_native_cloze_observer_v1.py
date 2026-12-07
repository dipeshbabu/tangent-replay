"""One original native Pythia forward with optional read-only anchor observers.

No interventions, substitutions, custom floating-point kernels or extra model
forwards are introduced. Torch is imported only when execution is requested.
The caller owns checkpoint loading, terminal caching and outcome reporting.
"""
from __future__ import annotations

import time

import numpy as np


def observe(model, input_ids, *, capture_anchors=False):
    import torch
    from experiments.pythia_compiler_study.cuda_reference import model_identity

    parameters = tuple(model.parameters())
    if not parameters or any(value.dtype != torch.float32 or value.device.type != "cuda" for value in parameters):
        raise ValueError("The native observation requires resident CUDA FP32 parameters.")
    device = parameters[0].device
    if any(value.device != device for value in parameters):
        raise ValueError("All native parameters must use one device.")
    if any(module.training for module in model.modules()) or not model.config.use_parallel_residual:
        raise ValueError("Deterministic native parallel-residual evaluation is required.")
    if (model.config._attn_implementation != "eager" or torch.is_autocast_enabled()
            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or torch.get_float32_matmul_precision() != "highest"):
        raise ValueError("The frozen original-FP32 eager native profile changed.")
    if any(module._forward_hooks or module._forward_pre_hooks for module in model.modules()):
        raise ValueError("The original-model feasibility worker must start without external forward hooks.")
    if any("_attn" in block.attention.__dict__ for block in model.gpt_neox.layers):
        raise ValueError("An attention-function replacement is outside this original-native observation profile.")
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("One nonempty unpadded native input is required.")
    initial = model_identity(model)
    handles, captured, arrays = [], {}, {}
    layers = len(model.gpt_neox.layers)
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    try:
        if capture_anchors:
            for layer, block in enumerate(model.gpt_neox.layers):
                def residual(module, args, layer=layer):
                    captured["R" + str(layer)] = args[0].detach().clone()

                def attention(module, args, output, layer=layer):
                    captured["A" + str(layer)] = output[0].detach().clone()

                def mlp(module, args, output, layer=layer):
                    captured["M" + str(layer)] = output.detach().clone()

                def heads(module, args, layer=layer):
                    captured["H" + str(layer)] = args[0].detach().clone()

                handles.extend((block.register_forward_pre_hook(residual),
                                block.attention.register_forward_hook(attention),
                                block.mlp.register_forward_hook(mlp),
                                block.attention.dense.register_forward_pre_hook(heads)))

            def final_residual(module, args):
                captured["R" + str(layers)] = args[0].detach().clone()

            def normalized(module, args, output):
                captured["N"] = output.detach().clone()

            handles.extend((model.gpt_neox.final_layer_norm.register_forward_pre_hook(final_residual),
                            model.gpt_neox.final_layer_norm.register_forward_hook(normalized)))
        with torch.inference_mode():
            output = model(ids, use_cache=False, return_dict=True)
            scores = output.logits[0, -1]
            if scores.dtype != torch.float32 or scores.shape != (model.config.vocab_size,):
                raise ValueError("The original native forward changed its final-vector contract.")
            arrays["full_logits"] = scores.detach().cpu().numpy().copy()
            arrays["input_ids"] = ids[0].cpu().numpy().copy()
            for name, value in captured.items():
                if tuple(value.shape) != (1, ids.shape[1], model.config.hidden_size) or value.dtype != torch.float32:
                    raise ValueError("A read-only native observer captured an unexpected shape or dtype.")
                arrays[name] = value.cpu().numpy().copy()
            if captured:
                del value
            if capture_anchors:
                arrays["Y"] = arrays["full_logits"]
            del scores, output
        torch.cuda.synchronize(device)
    finally:
        for handle in reversed(handles):
            handle.remove()
        captured.clear()
    elapsed = time.perf_counter() - started
    unchanged = model_identity(model) == initial
    if not unchanged:
        raise RuntimeError("Original native observation changed model parameters, buffers or hooks.")
    after = torch.cuda.memory_allocated(device)
    return arrays, {
        "native_full_forwards": 1, "native_elapsed_and_delivery_seconds": elapsed,
        "state_restored": unchanged, "before_allocated_bytes": before, "after_allocated_bytes": after,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "capture_anchors": bool(capture_anchors), "anchor_names": sorted(name for name in arrays if name not in ("input_ids", "full_logits")),
        "native_geometry": {"candidate_batch": 1, "token_rows": int(ids.shape[1]),
                            "hidden_width": model.config.hidden_size, "layers": layers,
                            "vocabulary_rows": model.config.vocab_size,
                            "full_sequence_native_projection": True},
        "observer_policy": "Read-only detach/clone hooks on original operators; no replacements, custom math or extra model forwards",
        "finite_logits": bool(np.isfinite(arrays["full_logits"]).all()),
        "resource_scope": "Original eager forward with caller-owned resident weights; retained native cuBLAS initialization is measured, not used to discard behavioral outcomes",
    }
