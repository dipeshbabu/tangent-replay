"""Independent literal interventions through the original complete HF model."""
from __future__ import annotations


def native_reference(model, record, masks, return_logits=False):
    """Evaluate every mask independently using the native full-model forward.

    ``full_logits`` is the unmodified recipient's final-token CPU readout.
    ``logits`` contains final-token CPU readouts in mask order when requested.
    Attention replacements occur at the native output projection's input, so
    the projection bias and the parallel residual merge execute natively.
    The caller owns the model during this hook-based reference evaluation.
    """
    import torch
    import numpy as np

    if model.training or not model.config.use_parallel_residual:
        raise ValueError("Reference execution requires deterministic parallel residual blocks.")
    recipient_ids = record["input_ids"]
    donor_ids = record["donor_input_ids"]
    if len(recipient_ids) == 0 or len(recipient_ids) != len(donor_ids):
        raise ValueError("Recipient and donor must have the same nonzero token length.")
    labels = record["labels"]
    if len(labels) != 2 or any(not 0 <= int(label) < model.config.vocab_size for label in labels):
        raise ValueError("The contrast requires two vocabulary token IDs.")
    layers = model.gpt_neox.layers
    heads = model.config.num_attention_heads
    width = model.config.hidden_size
    if width % heads:
        raise ValueError("The native hidden width must divide into whole heads.")
    head_width = width // heads
    nodes = len(layers) * (heads + 1)
    if isinstance(masks, torch.Tensor):
        mask_tensor = masks.to(dtype=torch.bool, device="cpu")
    else:
        mask_tensor = torch.as_tensor(np.asarray(masks, dtype=bool), dtype=torch.bool, device="cpu")
    if mask_tensor.numel() == 0:
        mask_tensor = mask_tensor.reshape(0, nodes)
    elif mask_tensor.ndim == 1:
        mask_tensor = mask_tensor.unsqueeze(0)
    if mask_tensor.ndim != 2 or mask_tensor.shape[1] != nodes:
        raise ValueError("Each mask must contain one bit per head and MLP.")
    device = next(model.parameters()).device
    recipient = torch.as_tensor(recipient_ids, dtype=torch.long, device=device).reshape(1, -1)
    donor = torch.as_tensor(donor_ids, dtype=torch.long, device=device).reshape(1, -1)
    donor_heads = {}
    donor_mlps = {}
    handles = []

    def capture_heads(index):
        def capture(module, inputs):
            donor_heads[index] = inputs[0].detach().clone()
        return capture

    def capture_mlp(index):
        def capture(module, inputs, output):
            donor_mlps[index] = output.detach().clone()
        return capture

    try:
        for index, layer in enumerate(layers):
            handles.append(layer.attention.dense.register_forward_pre_hook(capture_heads(index)))
            handles.append(layer.mlp.register_forward_hook(capture_mlp(index)))
        with torch.inference_mode():
            model(donor, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if len(donor_heads) != len(layers) or len(donor_mlps) != len(layers):
        raise RuntimeError("The donor forward did not capture every declared component.")
    with torch.inference_mode():
        clean_logits = model(recipient, use_cache=False).logits[0, -1].detach().cpu().clone()

    def replace_heads(index, retained):
        selector = retained.to(device=device).reshape(1, 1, heads, 1)
        saved = donor_heads[index].reshape(1, len(donor_ids), heads, head_width)

        def replace(module, inputs):
            value = inputs[0]
            shaped = value.reshape(value.shape[0], value.shape[1], heads, head_width)
            patched = torch.where(selector, shaped, saved).reshape_as(value)
            return (patched, *inputs[1:])
        return replace

    def replace_mlp(index):
        def replace(module, inputs, output):
            return donor_mlps[index]
        return replace

    contrasts = []
    readouts = []
    for mask in mask_tensor:
        handles = []
        try:
            for index, layer in enumerate(layers):
                offset = index * (heads + 1)
                handles.append(layer.attention.dense.register_forward_pre_hook(
                    replace_heads(index, mask[offset:offset + heads])))
                if not bool(mask[offset + heads]):
                    handles.append(layer.mlp.register_forward_hook(replace_mlp(index)))
            with torch.inference_mode():
                logits = model(recipient, use_cache=False).logits[0, -1]
                contrasts.append(float((logits[int(labels[0])] - logits[int(labels[1])]).cpu()))
                if return_logits:
                    readouts.append(logits.detach().cpu().clone())
                del logits
        finally:
            for handle in handles:
                handle.remove()
    result = {"contrasts": contrasts, "full_logits": clean_logits,
              "native_mask_forward_calls": len(contrasts),
              "native_preparation_forward_calls": 2}
    if return_logits:
        result["logits"] = torch.stack(readouts) if readouts else clean_logits.new_empty((0, clean_logits.numel()))
    return result


def audit_selected(model, record, mask, expected_logits, absolute_tolerance=1e-4):
    """Compare one selected-circuit readout with independent literal execution.

    The acceptance fields require absolute contrast agreement, scaled full-
    vocabulary infinity/L2 agreement and matching unrestricted argmax tokens.
    The full-vocabulary absolute discrepancy is retained as a diagnostic.
    """
    import torch

    native = native_reference(model, record, mask, return_logits=True)
    actual = native["logits"][0]
    candidate = torch.as_tensor(expected_logits).detach().cpu().reshape(-1)
    if candidate.shape != actual.shape:
        raise ValueError("The selected-circuit audit requires every vocabulary logit.")
    first, second = (int(label) for label in record["labels"])
    candidate_contrast = float(candidate[first] - candidate[second])
    contrast_error = abs(candidate_contrast - native["contrasts"][0])
    reference = actual.double()
    candidate = candidate.double()
    finite = bool(torch.isfinite(reference).all() and torch.isfinite(candidate).all())
    difference = candidate - reference
    maximum = float(difference.abs().max())
    scaled_infinity = maximum / max(1.0, float(reference.abs().max()))
    scaled_l2 = float(torch.linalg.vector_norm(difference)) / max(1.0, float(torch.linalg.vector_norm(reference)))
    argmax_matches = int(candidate.argmax()) == int(reference.argmax())
    passed = (finite and contrast_error <= absolute_tolerance
              and scaled_infinity <= absolute_tolerance and scaled_l2 <= absolute_tolerance
              and argmax_matches)
    return {"passed": passed, "finite": finite, "maximum_absolute_error": maximum,
            "scaled_infinity_error": scaled_infinity, "scaled_l2_error": scaled_l2,
            "contrast_absolute_error": contrast_error, "argmax_matches": argmax_matches,
            "native_argmax": int(reference.argmax()), "candidate_argmax": int(candidate.argmax()),
            "vocabulary_rows": actual.numel(), "absolute_contrast_tolerance": absolute_tolerance,
            "scaled_vocabulary_tolerance": absolute_tolerance}
