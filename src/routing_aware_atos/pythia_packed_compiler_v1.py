"""Pack causal live rows while preserving native one-candidate T-row operators.

Row-local operations are equivalent under this transformation in real
arithmetic. Native FP32 row-position equivalence requires independent
qualification. A fixed matrix shape alone supplies no universal bit guarantee.
"""
from __future__ import annotations

import operator

import numpy as np
import torch

from .pythia_canonical_compiler_v1 import _preprojection, _project
from .pythia_shared_compiler_v1 import _last_attention, _row_requests


def _cache_storage(caches):
    storages = {}
    signature_bytes = 0
    largest_mlp_row = 0
    for kind, entries in caches.items():
        for entry in entries:
            if entry is None:
                continue
            key, values = entry
            if kind == "mlp":
                signature_bytes += len(key) + 8 * len(values)
                tensors = values.values()
            else:
                signature_bytes += sum(len(part) for part in key)
                tensors = (values,)
            for value in tensors:
                storage = value.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
                if kind == "mlp":
                    largest_mlp_row = max(largest_mlp_row, storage.nbytes())
    return sum(storages.values()), signature_bytes, largest_mlp_row


def _root_mlp(context, masks, last, counters, pack_mlp, operator_engine=None):
    """Prepare the same common root rows once for either sharing policy."""
    heads = context.model.config.num_attention_heads
    retained = np.flatnonzero(masks[:, heads])
    if not len(retained):
        return None
    length = context.input_ids.shape[1]
    tokens = (list(range(context.first_difference, length)) if np.any(last[retained] > 0)
              else [length - 1])
    if pack_mlp:
        packet = torch.zeros_like(context.embedding)
        indices = torch.as_tensor(tokens, device=packet.device, dtype=torch.long)
        packet[0, :len(tokens)] = context.embedding[0, indices]
        output_slots = list(range(len(tokens)))
    else:
        packet, output_slots = context.embedding, tokens
    block = context.model.gpt_neox.layers[0]
    output = (block.mlp(block.post_attention_layernorm(packet)) if operator_engine is None
              else operator_engine.mlp(0, packet))
    rows = {token: output[0, slot].clone() for token, slot in zip(tokens, output_slots)}
    counters["unique_mlp_token_rows"] += len(tokens)
    counters["physical_mlp_token_rows"] += length
    counters["mlp_padded_slots"] += length - len(tokens) if pack_mlp else 0
    counters["mlp_unrequested_native_rows"] += 0 if pack_mlp else length - len(tokens)
    counters["mlp_native_calls"] += 1
    counters["mlp_packed_calls"] += int(pack_mlp)
    counters["first_block_mlp_token_rows"] = len(tokens)
    counters["first_block_mlp_physical_rows"] = length
    return b"", rows


def _attention_slab(context, entering, masks, gpu_masks, layer, sharing, caches, counters, operator_engine=None):
    model = context.model
    heads = model.config.num_attention_heads
    block = model.gpt_neox.layers[layer]
    offset = layer * (heads + 1)
    answer = context.donor_attention[layer].expand(len(masks), -1, -1).clone()
    reuse = sharing or layer == 0
    for candidate in np.flatnonzero(masks[:, offset:offset + heads].any(axis=1)):
        retained = masks[candidate, offset:offset + heads]
        prefix = masks[candidate, :offset].tobytes() if sharing else b""
        incoming_key = (prefix,)
        counters["expanded_attention_program_layers"] += 1
        counters["expanded_attention_output_projections"] += 1
        cached = caches["heads"][layer] if reuse else None
        if cached is not None and cached[0] == incoming_key:
            vectors = cached[1]
            counters["attention_cached_inputs"] += 1
        else:
            # The native call retains an owned, contiguous one-candidate input.
            source = entering[candidate:candidate + 1].clone()
            vectors = (_preprojection(context, block, source) if operator_engine is None
                       else operator_engine.preprojection(layer, source))
            counters["unique_attention_program_layers"] += 1
            if layer == 0:
                counters["first_block_attention_evaluations"] += 1
            if reuse:
                caches["heads"][layer] = (incoming_key, vectors)
        projection_key = (prefix, retained.tobytes())
        cached = caches["projection"][layer] if reuse else None
        if cached is not None and cached[0] == projection_key:
            attention = cached[1]
            counters["attention_cached_projections"] += 1
        else:
            retained_mask = gpu_masks[candidate, offset:offset + heads]
            attention = (_project(context, block, vectors, retained_mask, layer) if operator_engine is None
                         else operator_engine.project(layer, vectors, retained_mask))
            counters["unique_attention_output_projections"] += 1
            if reuse:
                caches["projection"][layer] = (projection_key, attention)
        answer[candidate] = attention[0]
    return answer


def _scatter_rows(destination, candidate_rows, token_rows, source, source_slots):
    device = destination.device
    candidates = torch.as_tensor(candidate_rows, device=device, dtype=torch.long)
    tokens = torch.as_tensor(token_rows, device=device, dtype=torch.long)
    slots = torch.as_tensor(source_slots, device=device, dtype=torch.long)
    destination[candidates, tokens] = source[slots]


def _mlp_slab(context, entering, masks, last, layer, sharing, caches, root_consumed, counters, pack_mlp,
              operator_engine=None):
    length = context.input_ids.shape[1]
    heads = context.model.config.num_attention_heads
    block = context.model.gpt_neox.layers[layer]
    offset = layer * (heads + 1)
    candidates, tokens = _row_requests(masks, last, layer, heads, context.first_difference, length)
    answer = context.donor_mlp[layer].expand(len(masks), -1, -1).clone()
    counters["required_mlp_token_rows"] += len(candidates)
    counters["expanded_mlp_token_rows"] += len(candidates)
    counters["maximum_slab_row_requests"] = max(counters["maximum_slab_row_requests"], len(candidates))
    if not candidates:
        return answer
    reuse = sharing or layer == 0
    old = caches["mlp"][layer] if reuse else None
    missing, destinations, key_indices = [], [], {}
    hit_candidates, hit_tokens = [], []
    prefixes = []
    for candidate, token in zip(candidates, tokens):
        prefix = masks[candidate, :offset].tobytes() if sharing else b""
        prefixes.append(prefix)
        if old is not None and old[0] == prefix and token in old[1]:
            hit_candidates.append(candidate)
            hit_tokens.append(token)
            continue
        key = (prefix, token) if reuse else (candidate, token)
        if key not in key_indices:
            key_indices[key] = len(missing)
            missing.append((candidate, token, prefix))
            destinations.append([])
        destinations[key_indices[key]].append((candidate, token))
    if hit_candidates:
        unique_tokens = sorted(set(hit_tokens))
        token_slots = {token: index for index, token in enumerate(unique_tokens)}
        cached_values = torch.stack([old[1][token] for token in unique_tokens])
        _scatter_rows(answer, hit_candidates, hit_tokens, cached_values,
                      [token_slots[token] for token in hit_tokens])
        del cached_values
    if reuse:
        last_prefix = prefixes[-1]
        next_rows = dict(old[1]) if old is not None and old[0] == last_prefix else {}
    else:
        last_prefix, next_rows = None, None
    # Avoid retaining obsolete row-cache entries while new compact values form.
    if layer != 0 and reuse:
        caches["mlp"][layer] = None
    old = None
    if layer == 0:
        newly_consumed = set(tokens) - root_consumed
        root_consumed.update(newly_consumed)
        counters["mlp_cached_rows"] += len(candidates) - len(newly_consumed)
        if missing:
            raise AssertionError("The prepared common-root rows do not cover their declared demand.")
    else:
        counters["unique_mlp_token_rows"] += len(missing)
        counters["mlp_cached_rows"] += len(candidates) - len(missing)
    if pack_mlp:
        groups = [list(range(start, min(start + length, len(missing))))
                  for start in range(0, len(missing), length)]
    else:
        by_input = {}
        for index, (candidate, token, prefix) in enumerate(missing):
            key = prefix if reuse else candidate
            by_input.setdefault(key, []).append(index)
        groups = list(by_input.values())
    for indices in groups:
        selected = [missing[index] for index in indices]
        if pack_mlp:
            packet = torch.zeros_like(context.embedding)
            rows = torch.as_tensor([item[0] for item in selected], device=packet.device, dtype=torch.long)
            positions = torch.as_tensor([item[1] for item in selected], device=packet.device, dtype=torch.long)
            packet[0, :len(selected)] = entering[rows, positions]
            source_slots = list(range(len(selected)))
        else:
            # A candidate requesting an earlier row still has future mixing,
            # so all of its required full-sequence inputs are live. A final-
            # row-only candidate may contain donor-filled dead earlier rows.
            candidate = next((item[0] for item in selected if item[1] != length - 1), selected[0][0])
            packet = entering[candidate:candidate + 1].clone()
            source_slots = [item[1] for item in selected]
        output = (block.mlp(block.post_attention_layernorm(packet)) if operator_engine is None
                  else operator_engine.mlp(layer, packet))[0]
        target_rows, target_tokens, output_slots = [], [], []
        for index, (_, token, prefix), source_slot in zip(indices, selected, source_slots):
            for candidate, target_token in destinations[index]:
                target_rows.append(candidate)
                target_tokens.append(target_token)
                output_slots.append(source_slot)
            if reuse and prefix == last_prefix:
                # Own exactly D values, never a view retaining the packet/slab.
                next_rows[token] = output[source_slot].clone()
        _scatter_rows(answer, target_rows, target_tokens, output, output_slots)
        counters["physical_mlp_token_rows"] += length
        counters["mlp_padded_slots"] += length - len(selected) if pack_mlp else 0
        counters["mlp_unrequested_native_rows"] += 0 if pack_mlp else length - len(selected)
        counters["mlp_native_calls"] += 1
        counters["mlp_packed_calls"] += int(pack_mlp)
    if reuse:
        caches["mlp"][layer] = (last_prefix, next_rows)
    return answer


def _identical_input_output(context, inverse, return_logits, return_hidden, operator_engine=None):
    model = context.model
    with torch.inference_mode():
        scores = context.clean_logits[0].detach().cpu()
        result = {"contrasts": [float(scores[context.labels[0]] - scores[context.labels[1]])] * len(inverse)}
        if return_logits:
            result["logits"] = scores.unsqueeze(0).expand(len(inverse), -1).clone()
        if return_hidden:
            residual = context.embedding
            for layer in range(model.config.num_hidden_layers):
                residual = context.donor_mlp[layer] + context.donor_attention[layer] + residual
            normalized = (model.gpt_neox.final_layer_norm(residual) if operator_engine is None
                          else operator_engine.normalize(residual))
            state = normalized[0, -1].detach().cpu()
            result["final_query_states"] = state.unsqueeze(0).expand(len(inverse), -1).clone()
    return result


def evaluate_packed(context, masks, batch=128, sharing=True, return_logits=False, return_hidden=False,
                    pack_mlp=True, pack_readout=True, operator_engine=None):
    """Evaluate a bank using candidate slabs and original-T native row packets.

    ``batch`` bounds the working candidate slab. Native matrix operations keep
    candidate dimension one and token dimension T. Exact incoming mask-prefix
    identities enable optional cross-intervention reuse within this Context.
    Disabling either packing flag retains the same slab and cache policies.
    Masks are uploaded once, and requested outputs are delivered after all
    candidate/layer work. Native attention transport adapters remain external.
    An optional operator engine supplies the same original-shaped primitives;
    its caller owns preparation, qualification and cleanup.
    """
    try:
        batch = operator.index(batch)
    except TypeError as error:
        raise ValueError("The working candidate slab size must be a positive integer.") from error
    if batch < 1:
        raise ValueError("The working candidate slab size must be a positive integer.")
    model = context.model
    if any(module.training for module in model.modules()) or not model.config.use_parallel_residual:
        raise ValueError("Deterministic native parallel-residual evaluation is required.")
    if context.embedding.dtype != torch.float32 or any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("The native row-packing profile requires independently qualified FP32 operators.")
    if context.embedding.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("The native FP32 packing profile disables TF32 matmul.")
    values = np.asarray(masks)
    if values.dtype != np.bool_:
        if (not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values)
                or not np.isfinite(values).all() or not np.all((values == 0) | (values == 1))):
            raise ValueError("Every inclusion mask must contain finite binary values.")
    masks = values.astype(bool, copy=False)
    layers, heads = model.config.num_hidden_layers, model.config.num_attention_heads
    length, width = context.input_ids.shape[1], model.config.hidden_size
    if layers < 1 or not 0 <= context.first_difference <= length:
        raise ValueError("A nonempty native block stack and valid prefix boundary are required.")
    if masks.ndim != 2 or not len(masks) or masks.shape[1] != layers * (heads + 1):
        raise ValueError("A nonempty bank with one whole-head/MLP inclusion bit per component is required.")
    if operator_engine is not None:
        operator_engine.validate(context)
    unique, inverse = np.unique(masks, axis=0, return_inverse=True)
    last = _last_attention(unique, layers, heads)
    counters = {name: 0 for name in (
        "expanded_attention_program_layers", "unique_attention_program_layers",
        "expanded_attention_output_projections", "unique_attention_output_projections",
        "attention_cached_inputs", "attention_cached_projections", "required_mlp_token_rows",
        "expanded_mlp_token_rows", "unique_mlp_token_rows", "physical_mlp_token_rows",
        "mlp_cached_rows", "mlp_native_calls", "mlp_packed_calls", "mlp_padded_slots",
        "mlp_unrequested_native_rows", "maximum_slab_row_requests",
        "first_block_attention_evaluations", "first_block_mlp_token_rows", "first_block_mlp_physical_rows",
        "required_readout_rows", "physical_readout_rows", "readout_native_calls", "readout_packed_calls",
        "readout_padded_slots", "readout_unrequested_native_rows",
        "full_sequence_normalization_calls", "full_sequence_readout_calls", "attention_program_layers", "mlp_token_rows")}
    mode = "native_row_packed_shared" if sharing else "native_row_packed_first_block_cache"
    common = {"candidate_count": len(masks), "unique_programs": len(unique), "candidate_batch": batch,
              "mode": mode, "sharing": bool(sharing), "pack_mlp": bool(pack_mlp), "pack_readout": bool(pack_readout),
              "operator_backend": "eager_native" if operator_engine is None else type(operator_engine).__name__,
              "native_geometry": {"candidate_batch": 1, "token_rows": length,
                                  "native_full_sequence_attention": True, "native_full_sequence_mlp_packets": True,
                                  "full_sequence_normalization": True, "full_sequence_readout": True},
              "numerical_scope": "Row-local equivalence in real arithmetic. FP32 row-position agreement is a separate qualification requirement."}
    if context.first_difference == length:
        result = _identical_input_output(context, inverse, return_logits, return_hidden, operator_engine)
        counters["full_sequence_normalization_calls"] = int(return_hidden)
        result.update(common, counters=counters, identical_input_shortcut=True,
                      plan_memory={"maximum_working_candidates": 1, "peak_native_cache_bytes": 0,
                                   "largest_mlp_cached_row_storage_bytes": 0})
        if operator_engine is not None:
            operator_engine.validate(context)
        return result
    caches = {name: [None] * layers for name in ("heads", "projection", "mlp")}
    peaks = {"cache_bytes": 0, "signature_bytes": 0, "mlp_row_bytes": 0}

    def note_cache():
        storage, signatures, row = _cache_storage(caches)
        peaks["cache_bytes"] = max(peaks["cache_bytes"], storage)
        peaks["signature_bytes"] = max(peaks["signature_bytes"], signatures)
        peaks["mlp_row_bytes"] = max(peaks["mlp_row_bytes"], row)

    dtype, device = context.embedding.dtype, context.embedding.device
    states = (torch.empty((len(unique), width), device=device, dtype=dtype)
              if pack_readout or return_hidden else None)
    gpu_masks = torch.as_tensor(unique, device=device, dtype=torch.bool)
    contrasts = torch.empty(len(unique), device=device, dtype=dtype)
    logits = torch.empty((len(unique), model.config.vocab_size), device=device, dtype=dtype) if return_logits else None
    root_consumed = set()
    try:
        with torch.inference_mode():
            caches["mlp"][0] = _root_mlp(context, unique, last, counters, pack_mlp, operator_engine)
            note_cache()
            for start in range(0, len(unique), batch):
                end = min(start + batch, len(unique))
                slab = unique[start:end]
                residual = context.embedding.expand(len(slab), -1, -1).clone()
                for layer in range(layers):
                    entering = residual
                    attention = _attention_slab(context, entering, slab, gpu_masks[start:end], layer, sharing,
                                                caches, counters, operator_engine)
                    note_cache()
                    mlp = _mlp_slab(context, entering, slab, last[start:end], layer, sharing,
                                    caches, root_consumed, counters, pack_mlp, operator_engine)
                    note_cache()
                    # Match the original native parallel merge and operand order.
                    residual = mlp + attention + entering
                for candidate in range(len(slab)):
                    normalized = (model.gpt_neox.final_layer_norm(residual[candidate:candidate + 1]) if operator_engine is None
                                  else operator_engine.normalize(residual[candidate:candidate + 1]))
                    if states is not None:
                        states[start + candidate] = normalized[0, -1]
                    counters["full_sequence_normalization_calls"] += 1
                    if not pack_readout:
                        scores = (model.embed_out(normalized) if operator_engine is None
                                  else operator_engine.readout(normalized))[0, -1]
                        first, second = context.labels
                        contrasts[start + candidate] = scores[first] - scores[second]
                        if return_logits:
                            logits[start + candidate] = scores
                        counters["readout_native_calls"] += 1
                        counters["full_sequence_readout_calls"] += 1
                        counters["physical_readout_rows"] += length
                        counters["readout_unrequested_native_rows"] += length - 1
                        del scores
                del residual, entering, attention, mlp, normalized
            counters["required_readout_rows"] = len(unique)
            for start in range(0, len(unique) if pack_readout else 0, length):
                end = min(start + length, len(unique))
                packet = torch.zeros_like(context.embedding)
                packet[0, :end - start] = states[start:end]
                scores = (model.embed_out(packet) if operator_engine is None
                          else operator_engine.readout(packet))[0, :end - start]
                first, second = context.labels
                contrasts[start:end] = scores[:, first] - scores[:, second]
                if return_logits:
                    logits[start:end] = scores
                counters["readout_native_calls"] += 1
                counters["readout_packed_calls"] += 1
                counters["full_sequence_readout_calls"] += 1
                counters["physical_readout_rows"] += length
                counters["readout_padded_slots"] += length - (end - start)
                del scores, packet
            delivered_contrasts = contrasts.cpu()
            delivered_logits = logits.cpu() if return_logits else None
            hidden = states.cpu() if return_hidden else None
    finally:
        caches.clear()
    counters["attention_program_layers"] = counters["unique_attention_program_layers"]
    counters["mlp_token_rows"] = counters["physical_mlp_token_rows"]
    element_size = context.embedding.element_size()
    result = {**common, "contrasts": delivered_contrasts[inverse].double().tolist(), "counters": counters,
              "identical_input_shortcut": False,
              "plan_memory": {"mask_bytes": unique.nbytes, "inverse_index_bytes": inverse.nbytes,
                              "last_attention_bytes": last.nbytes,
                              "gpu_mask_bytes": gpu_masks.numel() * gpu_masks.element_size(),
                              "maximum_working_candidates": min(batch, len(unique)),
                              "working_residual_bytes": min(batch, len(unique)) * length * width * element_size,
                              "slab_tensor_payload_bound_bytes": 5 * min(batch, len(unique)) * length * width * element_size,
                              "normalized_final_state_bytes": states.numel() * states.element_size() if states is not None else 0,
                              "peak_native_cache_bytes": peaks["cache_bytes"],
                              "peak_retained_signature_payload_bytes": peaks["signature_bytes"],
                              "largest_mlp_cached_row_storage_bytes": peaks["mlp_row_bytes"],
                              "remaining_native_cache_bytes": 0},
              "cache_memory_scope": "Retained entries measured after attention and MLP cache updates. Replacement values, row packets and native workspace require allocator peak measurements.",
              "slab_memory_scope": "The slab bound covers its five full-size eager merge tensors. Cache, final states, row packets, indices and native workspace are separate.",
              "equivalence_scope": "Exact complete prior-block mask prefixes and token positions within this fixed Context. Both policies share the common root."}
    if return_logits:
        result["logits"] = delivered_logits[inverse]
    if return_hidden:
        result["final_query_states"] = hidden[inverse]
    if operator_engine is not None:
        operator_engine.validate(context)
    return result
