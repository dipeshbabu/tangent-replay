"""Native parallel-residual execution for whole-head and MLP interventions."""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch


MODES = ("dense", "prefix", "skip", "grouped", "serial", "routing", "rows", "compiled")


@contextmanager
def temporary_hooks(handles):
    try:
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


@dataclass
class Context:
    model: object
    input_ids: torch.Tensor
    donor_ids: torch.Tensor
    labels: tuple
    embedding: torch.Tensor
    donor_heads: list
    donor_attention: list
    donor_mlp: list
    clean_logits: torch.Tensor
    position_ids: torch.Tensor
    cache_position: torch.Tensor
    position_embeddings: tuple
    causal_mask: torch.Tensor
    first_difference: int


def _ids(value, device):
    result = torch.as_tensor(value, dtype=torch.long, device=device)
    if result.ndim == 1:
        result = result.unsqueeze(0)
    if result.ndim != 2 or result.shape[0] != 1 or result.shape[1] == 0:
        raise ValueError("One nonempty, unpadded sequence is required.")
    return result


def _capture(model, ids, components=True):
    heads, attention, mlps = {}, {}, {}
    handles = []
    blocks = model.gpt_neox.layers if components else ()
    for index, block in enumerate(blocks):
        def capture_heads(module, args, index=index):
            heads[index] = args[0].detach().clone()
        def capture_attention(module, args, output, index=index):
            attention[index] = output[0].detach().clone()
        def capture_mlp(module, args, output, index=index):
            mlps[index] = output.detach().clone()
        handles.extend((block.attention.dense.register_forward_pre_hook(capture_heads),
                        block.attention.register_forward_hook(capture_attention),
                        block.mlp.register_forward_hook(capture_mlp)))
    with temporary_hooks(handles), torch.inference_mode():
        logits = model(ids, use_cache=False).logits[:, -1].detach()
    order = range(len(blocks))
    return ([heads[index] for index in order], [attention[index] for index in order],
            [mlps[index] for index in order], logits)


def prepare(model, input_ids, donor_ids, labels):
    if model.training or not model.config.use_parallel_residual:
        raise ValueError("Deterministic native parallel-residual evaluation is required.")
    device = next(model.parameters()).device
    recipient = _ids(input_ids, device)
    donor = _ids(donor_ids, device)
    if recipient.shape != donor.shape or len(labels) != 2:
        raise ValueError("Aligned recipient/donor inputs and two answer labels are required.")
    labels = tuple(int(value) for value in labels)
    if min(labels) < 0 or max(labels) >= model.config.vocab_size:
        raise ValueError("An answer label falls outside the native vocabulary.")
    _, _, _, clean_logits = _capture(model, recipient, components=False)
    donor_heads, donor_attention, donor_mlp, _ = _capture(model, donor)
    with torch.inference_mode():
        core = model.gpt_neox
        embedding = core.emb_dropout(core.embed_in(recipient))
        length = recipient.shape[1]
        positions = torch.arange(length, device=device)
        position_ids = positions.unsqueeze(0)
        rotary = core.rotary_emb(embedding, position_ids)
        causal = core._update_causal_mask(None, embedding, positions, None, False)
    differences = torch.nonzero(recipient[0] != donor[0]).flatten()
    first = int(differences[0]) if differences.numel() else length
    return Context(model, recipient, donor, labels, embedding, donor_heads,
                   donor_attention, donor_mlp, clean_logits,
                   position_ids, positions, rotary, causal, first)


def _native_attention(context, block, residual, head_bits, donor):
    heads = context.model.config.num_attention_heads
    width = context.model.config.hidden_size // heads
    bits = torch.as_tensor(head_bits, device=residual.device, dtype=torch.bool)
    def replace_heads(module, args):
        value = args[0].reshape(len(bits), residual.shape[1], heads, width)
        recorded = donor.reshape(1, residual.shape[1], heads, width)
        patched = torch.where(bits[:, None, :, None], value, recorded)
        return (patched.reshape(len(bits), residual.shape[1], -1),)
    handle = block.attention.dense.register_forward_pre_hook(replace_heads)
    with temporary_hooks([handle]):
        return block.attention(
            block.input_layernorm(residual), attention_mask=context.causal_mask,
            position_ids=context.position_ids, layer_past=None, use_cache=False,
            cache_position=context.cache_position,
            position_embeddings=context.position_embeddings,
        )[0]


def _execute(context, masks, mode, counters, return_residual=False):
    model = context.model
    count = len(masks)
    length = context.input_ids.shape[1]
    heads = model.config.num_attention_heads
    layers = model.config.num_hidden_layers
    residual = context.embedding.expand(count, -1, -1)
    last = np.full(count, -1, dtype=int)
    for layer in range(layers):
        last[masks[:, layer * (heads + 1):layer * (heads + 1) + heads].any(1)] = layer
    routed = mode in ("routing", "compiled")
    pruned = mode in ("rows", "compiled")
    prefix = mode != "dense"
    can_skip = mode != "dense" and mode != "prefix"
    for layer, block in enumerate(model.gpt_neox.layers):
        offset = layer * (heads + 1)
        head_bits = masks[:, offset:offset + heads]
        mlp_bits = masks[:, offset + heads]
        entering = residual
        active = np.flatnonzero(head_bits.any(1)) if routed else np.arange(count)
        if can_skip and not head_bits.any():
            active = np.empty(0, dtype=int)
        attention = context.donor_attention[layer].expand(count, -1, -1)
        if len(active):
            indices = torch.as_tensor(active, device=entering.device)
            source = entering if len(active) == count else entering.index_select(0, indices)
            output = _native_attention(context, block, source, head_bits[active], context.donor_heads[layer])
            counters["attention_program_layers"] += len(active)
            if len(active) == count:
                attention = output
            else:
                attention = attention.clone()
                attention[indices] = output

        mlp = context.donor_mlp[layer].expand(count, -1, -1)
        candidates = np.flatnonzero(mlp_bits) if routed else np.arange(count)
        if can_skip and not mlp_bits.any():
            candidates = np.empty(0, dtype=int)
        if len(candidates) and not pruned and not routed:
            start = context.first_difference if prefix else 0
            if start < length:
                output = block.mlp(block.post_attention_layernorm(entering[:, start:]))
                retained = torch.as_tensor(mlp_bits, device=entering.device)
                selected = torch.where(retained[:, None, None], output,
                                       context.donor_mlp[layer][:, start:])
                counters["mlp_token_rows"] += count * (length - start)
                if start == 0:
                    mlp = selected
                else:
                    mlp = mlp.clone()
                    mlp[:, start:] = selected
            residual = mlp + attention + entering
            continue
        batch_rows, token_rows = [], []
        for candidate in candidates:
            start = context.first_difference if prefix else 0
            positions = range(start, length)
            if pruned and layer >= last[candidate]:
                positions = (length - 1,)
            for token in positions:
                batch_rows.append(int(candidate))
                token_rows.append(token)
        if batch_rows:
            rows = torch.as_tensor(batch_rows, device=entering.device)
            tokens = torch.as_tensor(token_rows, device=entering.device)
            source = entering[rows, tokens].unsqueeze(1)
            output = block.mlp(block.post_attention_layernorm(source))[:, 0]
            counters["mlp_token_rows"] += len(batch_rows)
            retained = torch.as_tensor(mlp_bits[np.asarray(batch_rows)], device=entering.device)
            selected = torch.where(retained[:, None], output, context.donor_mlp[layer][0, tokens])
            mlp = mlp.clone()
            mlp[rows, tokens] = selected
        residual = mlp + attention + entering
    if return_residual:
        return residual
    return model.gpt_neox.final_layer_norm(residual[:, -1])


def canonical_readout(model, residual):
    """Preserve the native one-candidate, full-sequence projection geometry."""
    scores, states = [], []
    for index in range(len(residual)):
        normalized = model.gpt_neox.final_layer_norm(residual[index:index + 1])
        scores.append(model.embed_out(normalized)[:, -1].clone())
        states.append(normalized[:, -1].clone())
    return torch.cat(scores), torch.cat(states)


def evaluate(context, masks, mode="compiled", batch=16, return_logits=False, return_hidden=False):
    if mode not in MODES or int(batch) < 1:
        raise ValueError("A supported execution mode and positive batch are required.")
    masks = np.asarray(masks, dtype=bool)
    expected = context.model.config.num_hidden_layers * (context.model.config.num_attention_heads + 1)
    if masks.ndim != 2 or masks.shape[1] != expected or len(masks) == 0:
        raise ValueError("A nonempty bank with one bit per whole head and MLP is required.")
    unique, inverse = np.unique(masks, axis=0, return_inverse=True)
    kernel = mode
    if mode == "serial":
        batch, kernel = 1, "skip"
    if mode == "grouped":
        kernel = "skip"
        heads = context.model.config.num_attention_heads
        blocks = unique.reshape(len(unique), -1, heads + 1)
        signatures = np.stack((blocks[:, :, :heads].any(2), blocks[:, :, heads]), axis=2)
        groups = {}
        for index, signature in enumerate(signatures):
            groups.setdefault(signature.tobytes(), []).append(index)
        chunks = [np.asarray(group[start:start + int(batch)])
                  for group in groups.values() for start in range(0, len(group), int(batch))]
    else:
        chunks = [np.arange(start, min(start + int(batch), len(unique)))
                  for start in range(0, len(unique), int(batch))]
    dtype = context.clean_logits.dtype
    contrasts = torch.empty(len(unique), dtype=dtype)
    logits = torch.empty((len(unique), context.model.config.vocab_size), dtype=dtype) if return_logits else None
    hidden = torch.empty((len(unique), context.model.config.hidden_size), dtype=dtype) if return_hidden else None
    counters = {"attention_program_layers": 0, "mlp_token_rows": 0}
    with torch.inference_mode():
        for indices in chunks:
            residual = _execute(context, unique[indices], kernel, counters, return_residual=True)
            scores, state = canonical_readout(context.model, residual)
            a, b = context.labels
            contrasts[indices] = (scores[:, a] - scores[:, b]).detach().cpu()
            if return_logits:
                logits[indices] = scores.detach().cpu()
            if return_hidden:
                hidden[indices] = state.detach().cpu()
    result = {"contrasts": contrasts[inverse].double().tolist(),
              "unique_programs": len(unique), "candidate_count": len(masks),
              "counters": counters, "mode": mode, "candidate_batch": int(batch)}
    if return_logits:
        result["logits"] = logits[inverse]
    if return_hidden:
        result["final_query_states"] = hidden[inverse]
    return result
