"""Structural reuse with native single-candidate, full-token FP32 geometry."""
import numpy as np
import torch


def _preprojection(context, block, residual):
    projection = block.attention.dense
    block.attention.dense = torch.nn.Identity()
    try:
        return block.attention(
            block.input_layernorm(residual), attention_mask=context.causal_mask,
            position_ids=context.position_ids, layer_past=None, use_cache=False,
            cache_position=context.cache_position,
            position_embeddings=context.position_embeddings,
        )[0]
    finally:
        block.attention.dense = projection


def _project(context, block, vectors, retained, layer):
    heads = context.model.config.num_attention_heads
    width = context.model.config.hidden_size // heads
    length = context.input_ids.shape[1]
    keep = torch.as_tensor(retained, device=vectors.device, dtype=torch.bool).reshape(1, 1, heads, 1)
    native = vectors.reshape(1, length, heads, width)
    donor = context.donor_heads[layer].reshape(1, length, heads, width)
    mixed = torch.where(keep, native, donor).reshape(1, length, -1)
    return block.attention.dense(mixed)


def _retained_storage(caches):
    """Count cache storage once even if tensor objects share a backing store."""
    storages = {}
    signature_bytes = 0
    for entries in caches.values():
        for entry in entries:
            if entry is not None:
                key, value = entry
                signature_bytes += sum(len(part) for part in key if isinstance(part, bytes))
                storage = value.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values()), signature_bytes


def evaluate_canonical(context, masks, batch=1, sharing=True,
                       return_logits=False, return_hidden=False):
    """Evaluate exact structural classes without changing native matrix shapes.

    Every native component executes on one candidate and the complete original
    sequence. Complete ordered mask prefixes identify incoming computations
    within this fixed Context. Cached values never depend on activation hashes.
    """
    if int(batch) != 1:
        raise ValueError("Canonical native geometry requires candidate batch one.")
    model = context.model
    if model.training or not model.config.use_parallel_residual:
        raise ValueError("Deterministic parallel-residual execution is required.")
    layers = model.config.num_hidden_layers
    heads = model.config.num_attention_heads
    length = context.input_ids.shape[1]
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 2 or len(masks) == 0 or masks.shape[1] != layers * (heads + 1):
        raise ValueError("A nonempty whole-head/MLP bank is required.")
    unique, inverse = np.unique(masks, axis=0, return_inverse=True)
    caches = {name: [None] * layers for name in ("heads", "projection", "mlp")}
    counters = {name: 0 for name in (
        "expanded_attention_program_layers", "unique_attention_program_layers",
        "expanded_attention_output_projections", "unique_attention_output_projections",
        "expanded_mlp_token_rows", "unique_mlp_token_rows", "first_block_attention_evaluations",
        "first_block_mlp_token_rows", "attention_cached_inputs", "attention_cached_projections",
        "mlp_cached_rows", "full_sequence_readout_calls")}
    dtype = context.clean_logits.dtype
    contrasts = torch.empty(len(unique), dtype=dtype)
    logits = torch.empty((len(unique), model.config.vocab_size), dtype=dtype) if return_logits else None
    hidden = torch.empty((len(unique), model.config.hidden_size), dtype=dtype) if return_hidden else None
    with torch.inference_mode():
        for candidate, mask in enumerate(unique):
            residual = context.embedding
            for layer, block in enumerate(model.gpt_neox.layers):
                offset = layer * (heads + 1)
                head_bits = mask[offset:offset + heads]
                keep_mlp = bool(mask[offset + heads])
                reuse = sharing or layer == 0
                prefix = mask[:offset].tobytes() if sharing else b""
                incoming_key = (prefix,)
                attention = context.donor_attention[layer]
                if head_bits.any():
                    counters["expanded_attention_program_layers"] += 1
                    counters["expanded_attention_output_projections"] += 1
                    cached = caches["heads"][layer] if reuse else None
                    if cached is not None and cached[0] == incoming_key:
                        vectors = cached[1]
                        counters["attention_cached_inputs"] += 1
                    else:
                        vectors = _preprojection(context, block, residual)
                        counters["unique_attention_program_layers"] += 1
                        if layer == 0:
                            counters["first_block_attention_evaluations"] += 1
                        if reuse:
                            caches["heads"][layer] = (incoming_key, vectors)
                    projection_key = (prefix, head_bits.tobytes())
                    cached = caches["projection"][layer] if reuse else None
                    if cached is not None and cached[0] == projection_key:
                        attention = cached[1]
                        counters["attention_cached_projections"] += 1
                    else:
                        attention = _project(context, block, vectors, head_bits, layer)
                        counters["unique_attention_output_projections"] += 1
                        if reuse:
                            caches["projection"][layer] = (projection_key, attention)
                mlp = context.donor_mlp[layer]
                if keep_mlp:
                    counters["expanded_mlp_token_rows"] += length
                    cached = caches["mlp"][layer] if reuse else None
                    if cached is not None and cached[0] == incoming_key:
                        mlp = cached[1]
                        counters["mlp_cached_rows"] += length
                    else:
                        mlp = block.mlp(block.post_attention_layernorm(residual))
                        counters["unique_mlp_token_rows"] += length
                        if layer == 0:
                            counters["first_block_mlp_token_rows"] += length
                        if reuse:
                            caches["mlp"][layer] = (incoming_key, mlp)
                # Match GPTNeoXLayer's native parallel merge and operand order.
                residual = mlp + attention + residual
            # Physical M=T is part of the FP32 numerical contract.
            normalized = model.gpt_neox.final_layer_norm(residual)
            all_scores = model.embed_out(normalized)
            scores = all_scores[0, -1]
            a, b = context.labels
            contrasts[candidate] = (scores[a] - scores[b]).cpu()
            counters["full_sequence_readout_calls"] += 1
            if return_logits:
                logits[candidate] = scores.cpu()
            if return_hidden:
                hidden[candidate] = normalized[0, -1].cpu()
            del all_scores, scores, normalized, residual
    # Entries are filled monotonically and replacements preserve full-token
    # geometry. Final retained storage is therefore its maximum over this call.
    peak_cache_bytes, peak_signature_bytes = _retained_storage(caches)
    counters["attention_program_layers"] = counters["unique_attention_program_layers"]
    counters["mlp_token_rows"] = counters["unique_mlp_token_rows"]
    result = {
        "contrasts": contrasts[inverse].double().tolist(),
        "unique_programs": len(unique), "candidate_count": len(masks), "candidate_batch": 1,
        "mode": "canonical_structural_shared" if sharing else "canonical_first_block_cache",
        "sharing": bool(sharing), "counters": counters,
        "plan_memory": {"mask_bytes": unique.nbytes, "inverse_index_bytes": inverse.nbytes,
                        "peak_retained_signature_bytes": peak_signature_bytes,
                        "peak_native_cache_bytes": peak_cache_bytes,
                        "maximum_working_candidates": 1},
        "native_geometry": {"candidate_batch": 1, "token_rows": length,
                            "full_sequence_normalization": True, "full_sequence_readout": True},
        "equivalence_scope": "Exact complete prior-block mask prefixes within one fixed Context.",
        "cache_memory_scope": "Retained cache tensors at block boundaries; transient allocations require GPU peak measurement.",
    }
    if return_logits:
        result["logits"] = logits[inverse]
    if return_hidden:
        result["final_query_states"] = hidden[inverse]
    return result
