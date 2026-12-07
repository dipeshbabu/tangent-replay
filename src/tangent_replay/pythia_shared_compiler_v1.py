"""Bounded structural reuse across native Pythia intervention programs.

The equivalence relation uses complete previous-block mask histories within
one fixed Context. It never compares numerical activation values. The common
first-block cache is available to both execution modes.
"""
from dataclasses import dataclass

import numpy as np
import torch
from .pythia_compiler_v1 import canonical_readout


@dataclass
class FirstBlock:
    heads: torch.Tensor | None
    mlp: torch.Tensor


def _head_vectors(context, block, residual):
    """Execute native attention while exposing its preprojection vectors."""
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


def _prefix_plan(masks, layers, heads):
    """Intern exact ordered histories, with ordinary tuple equality checks."""
    identities = np.zeros((len(masks), layers), dtype=np.int64)
    signature_nodes = 1
    signature_payload_bytes = 0
    for layer in range(layers - 1):
        interned = {}
        offset = layer * (heads + 1)
        for candidate, mask in enumerate(masks):
            block_bits = mask[offset:offset + heads + 1].tobytes()
            key = (int(identities[candidate, layer]), block_bits)
            if key not in interned:
                interned[key] = len(interned)
                signature_payload_bytes += len(block_bits)
            identities[candidate, layer + 1] = interned[key]
        signature_nodes += len(interned)
    return identities, signature_nodes, signature_payload_bytes


def _last_attention(masks, layers, heads):
    last = np.full(len(masks), -1, dtype=np.int64)
    for layer in range(layers):
        offset = layer * (heads + 1)
        last[masks[:, offset:offset + heads].any(1)] = layer
    return last


def _row_requests(masks, last, layer, heads, first, length):
    candidates, tokens = [], []
    for candidate in np.flatnonzero(masks[:, layer * (heads + 1) + heads]):
        positions = range(first, length) if layer < last[candidate] else (length - 1,)
        for token in positions:
            candidates.append(int(candidate))
            tokens.append(token)
    return candidates, tokens


def _first_block(context, masks, last, counters):
    block = context.model.gpt_neox.layers[0]
    heads = context.model.config.num_attention_heads
    head_values = None
    if masks[:, :heads].any():
        head_values = _head_vectors(context, block, context.embedding)
        counters["unique_attention_program_layers"] += 1
        counters["first_block_attention_evaluations"] = 1
    retained = np.flatnonzero(masks[:, heads])
    mlp = context.donor_mlp[0].clone()
    if len(retained):
        length = context.input_ids.shape[1]
        positions = (range(context.first_difference, length)
                     if np.any(last[retained] > 0) else (length - 1,))
        tokens = torch.as_tensor(list(positions), device=mlp.device, dtype=torch.long)
        if len(tokens):
            values = block.mlp(block.post_attention_layernorm(context.embedding[:, tokens]))
            mlp[:, tokens] = values
            counters["unique_mlp_token_rows"] += len(tokens)
            counters["first_block_mlp_token_rows"] = len(tokens)
    return FirstBlock(head_values, mlp)


def _shared_heads(context, block, entering, candidates, keys, cached, counters):
    representatives, unique_keys, key_index = [], [], {}
    mapping = []
    for candidate, key in zip(candidates, keys):
        if key not in key_index:
            key_index[key] = len(representatives)
            representatives.append(int(candidate))
            unique_keys.append(key)
        mapping.append(key_index[key])
    values = torch.empty((len(unique_keys), *entering.shape[1:]),
                         device=entering.device, dtype=entering.dtype)
    missing = []
    for index, key in enumerate(unique_keys):
        if cached is not None and cached[0] == key:
            values[index] = cached[1]
            counters["attention_cached_inputs"] += 1
        else:
            missing.append(index)
    if missing:
        indices = torch.as_tensor([representatives[index] for index in missing], device=entering.device)
        actual = _head_vectors(context, block, entering.index_select(0, indices))
        values[torch.as_tensor(missing, device=entering.device)] = actual
        counters["unique_attention_program_layers"] += len(missing)
    # Own a single input's storage, rather than retaining the temporary batch.
    next_cache = (unique_keys[-1], values[-1].clone())
    return values, mapping, next_cache


def _attention_branch(context, block, entering, masks, layer, identities, first,
                      sharing, caches, counters):
    heads = context.model.config.num_attention_heads
    width = context.model.config.hidden_size // heads
    offset = layer * (heads + 1)
    head_bits = masks[:, offset:offset + heads]
    active = np.flatnonzero(head_bits.any(1))
    answer = context.donor_attention[layer].expand(len(masks), -1, -1)
    counters["expanded_attention_program_layers"] += len(active)
    counters["expanded_attention_output_projections"] += len(active)
    if not len(active):
        return answer
    keys = [int(identities[candidate, layer]) for candidate in active] if sharing else list(map(int, active))
    if layer == 0:
        values = first.heads
        mapping = [0] * len(active)
        keys = [0] * len(active)
    elif sharing:
        values, mapping, caches["heads"][layer] = _shared_heads(
            context, block, entering, active, keys, caches["heads"][layer], counters)
    else:
        indices = torch.as_tensor(active, device=entering.device)
        source = entering if len(active) == len(masks) else entering.index_select(0, indices)
        values = _head_vectors(context, block, source)
        mapping = list(range(len(active)))
        counters["unique_attention_program_layers"] += len(active)

    # First-block projection reuse is common to both comparison modes.
    group_projection = sharing or layer == 0
    representatives, projection_keys, source_indices, inverse = [], [], [], []
    groups = {}
    for position, candidate in enumerate(active):
        key = (keys[position], head_bits[candidate].tobytes()) if group_projection else (position, b"")
        if key not in groups:
            groups[key] = len(representatives)
            representatives.append(int(candidate))
            projection_keys.append(key)
            source_indices.append(mapping[position])
        inverse.append(groups[key])
    projected = torch.empty((len(representatives), *entering.shape[1:]),
                            dtype=entering.dtype, device=entering.device)
    cached = caches["projection"][layer] if group_projection else None
    missing = []
    for index, key in enumerate(projection_keys):
        if cached is not None and cached[0] == key:
            projected[index] = cached[1]
            counters["attention_cached_projections"] += 1
        else:
            missing.append(index)
    if missing:
        selected = torch.as_tensor([source_indices[index] for index in missing], device=entering.device)
        native = values.index_select(0, selected).reshape(len(missing), entering.shape[1], heads, width)
        bits = torch.as_tensor(head_bits[[representatives[index] for index in missing]], device=entering.device)
        donor = context.donor_heads[layer].reshape(1, entering.shape[1], heads, width)
        patched = torch.where(bits[:, None, :, None], native, donor).reshape(len(missing), entering.shape[1], -1)
        actual = block.attention.dense(patched)
        projected[torch.as_tensor(missing, device=entering.device)] = actual
        counters["unique_attention_output_projections"] += len(missing)
    if group_projection:
        caches["projection"][layer] = (projection_keys[-1], projected[-1].clone())
    actual = projected.index_select(0, torch.as_tensor(inverse, device=entering.device))
    if len(active) == len(masks):
        return actual
    answer = answer.clone()
    answer[torch.as_tensor(active, device=entering.device)] = actual
    return answer


def _mlp_branch(context, block, entering, masks, last, layer, identities, first,
                sharing, caches, counters):
    heads = context.model.config.num_attention_heads
    length = context.input_ids.shape[1]
    candidates, tokens = _row_requests(masks, last, layer, heads, context.first_difference, length)
    counters["expanded_mlp_token_rows"] += len(tokens)
    answer = context.donor_mlp[layer].expand(len(masks), -1, -1)
    if not candidates:
        return answer
    device = entering.device
    rows = torch.as_tensor(candidates, device=device)
    positions = torch.as_tensor(tokens, device=device)
    if layer == 0:
        actual = first.mlp[0, positions]
    elif not sharing:
        actual = block.mlp(block.post_attention_layernorm(entering[rows, positions].unsqueeze(1)))[:, 0]
        counters["unique_mlp_token_rows"] += len(tokens)
    else:
        representatives, row_keys, inverse, groups = [], [], [], {}
        for request, (candidate, token) in enumerate(zip(candidates, tokens)):
            key = (int(identities[candidate, layer]), token)
            if key not in groups:
                groups[key] = len(row_keys)
                row_keys.append(key)
                representatives.append(request)
            inverse.append(groups[key])
        values = torch.empty((len(row_keys), entering.shape[-1]), device=device, dtype=entering.dtype)
        cached = caches["mlp"][layer]
        cached_positions = {token: index for index, token in enumerate(cached[1])} if cached else {}
        missing = []
        for index, (key, token) in enumerate(row_keys):
            if cached is not None and cached[0] == key and token in cached_positions:
                values[index] = cached[2][cached_positions[token]]
                counters["mlp_cached_rows"] += 1
            else:
                missing.append(index)
        if missing:
            requested = torch.as_tensor([representatives[index] for index in missing], device=device)
            source = entering[rows[requested], positions[requested]].unsqueeze(1)
            output = block.mlp(block.post_attention_layernorm(source))[:, 0]
            values[torch.as_tensor(missing, device=device)] = output
            counters["unique_mlp_token_rows"] += len(missing)
        latest = row_keys[-1][0]
        kept = {token: values[index] for index, (key, token) in enumerate(row_keys) if key == latest}
        if cached is not None and cached[0] == latest:
            for token, value in zip(cached[1], cached[2]):
                kept.setdefault(token, value)
        ordered = tuple(sorted(kept))
        caches["mlp"][layer] = (latest, ordered, torch.stack([kept[token] for token in ordered]))
        actual = values.index_select(0, torch.as_tensor(inverse, device=device))
    answer = answer.clone()
    answer[rows, positions] = actual
    return answer


def _cache_bytes(first, caches):
    total = first.mlp.numel() * first.mlp.element_size()
    if first.heads is not None:
        total += first.heads.numel() * first.heads.element_size()
    for entries in caches.values():
        for entry in entries:
            if entry is not None:
                tensor = entry[-1]
                total += tensor.numel() * tensor.element_size()
    return total


def evaluate_shared(context, masks, batch=16, return_logits=False, return_hidden=False, sharing=True):
    """Evaluate a bank with bounded exact structural reuse.

    Unique-work counters count native executions after bounded caching. An
    evicted computation may execute again, so these are not minimum-work bounds.
    """
    if int(batch) < 1:
        raise ValueError("A positive physical candidate batch is required.")
    model = context.model
    if model.training or not model.config.use_parallel_residual:
        raise ValueError("Deterministic parallel-residual execution is required.")
    heads, layers = model.config.num_attention_heads, model.config.num_hidden_layers
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 2 or len(masks) == 0 or masks.shape[1] != layers * (heads + 1):
        raise ValueError("A nonempty whole-head/MLP candidate bank is required.")
    unique, inverse = np.unique(masks, axis=0, return_inverse=True)
    last = _last_attention(unique, layers, heads)
    identities, nodes, payload = _prefix_plan(unique, layers, heads) if sharing else (None, 0, 0)
    counters = {name: 0 for name in (
        "expanded_attention_program_layers", "unique_attention_program_layers",
        "expanded_attention_output_projections", "unique_attention_output_projections",
        "expanded_mlp_token_rows", "unique_mlp_token_rows", "attention_cached_inputs",
        "attention_cached_projections", "mlp_cached_rows", "first_block_attention_evaluations",
        "first_block_mlp_token_rows")}
    caches = {name: [None] * layers for name in ("heads", "projection", "mlp")}
    dtype = context.clean_logits.dtype
    contrasts = torch.empty(len(unique), dtype=dtype)
    logits = torch.empty((len(unique), model.config.vocab_size), dtype=dtype) if return_logits else None
    hidden = torch.empty((len(unique), model.config.hidden_size), dtype=dtype) if return_hidden else None
    peak_cache = 0
    with torch.inference_mode():
        first = _first_block(context, unique, last, counters)
        for start in range(0, len(unique), int(batch)):
            end = min(start + int(batch), len(unique))
            chunk = unique[start:end]
            chunk_ids = identities[start:end] if sharing else None
            residual = context.embedding.expand(len(chunk), -1, -1)
            for layer, block in enumerate(model.gpt_neox.layers):
                entering = residual
                attention = _attention_branch(context, block, entering, chunk, layer,
                                              chunk_ids, first, sharing, caches, counters)
                mlp = _mlp_branch(context, block, entering, chunk, last[start:end], layer,
                                  chunk_ids, first, sharing, caches, counters)
                residual = mlp + attention + entering
                peak_cache = max(peak_cache, _cache_bytes(first, caches))
            scores, state = canonical_readout(model, residual)
            a, b = context.labels
            contrasts[start:end] = (scores[:, a] - scores[:, b]).cpu()
            if return_logits:
                logits[start:end] = scores.cpu()
            if return_hidden:
                hidden[start:end] = state.cpu()
    # Compatibility counters describe actual native work, including common setup.
    counters["attention_program_layers"] = counters["unique_attention_program_layers"]
    counters["mlp_token_rows"] = counters["unique_mlp_token_rows"]
    result = {
        "contrasts": contrasts[inverse].double().tolist(), "unique_programs": len(unique),
        "candidate_count": len(masks), "candidate_batch": int(batch), "counters": counters,
        "mode": "structural_shared" if sharing else "compiled_first_block_cache",
        "sharing": bool(sharing),
        "plan_memory": {"mask_bytes": unique.nbytes, "last_attention_bytes": last.nbytes,
                        "prefix_identity_bytes": identities.nbytes if sharing else 0,
                        "signature_nodes": nodes, "signature_block_bit_bytes": payload,
                        "peak_native_cache_bytes": peak_cache,
                        "maximum_working_candidates": min(int(batch), len(unique))},
        "cache_memory_scope": "Retained tensors at block boundaries; transient allocations require GPU peak measurement.",
        "signature_memory_scope": "Interning dictionaries are transient; the integer identity matrix is retained.",
        "work_count_scope": "Executed native computations after bounded reuse, including common first-block caching.",
    }
    if return_logits:
        result["logits"] = logits[inverse]
    if return_hidden:
        result["final_query_states"] = hidden[inverse]
    return result
