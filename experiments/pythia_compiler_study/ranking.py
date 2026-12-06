"""Native node-gradient proposals for Pythia intervention banks.

The scores use donor-minus-recipient component differences and gradients along
five embedding interpolation points by default. This node-level proposal
heuristic is distinct from the published edge-level EAP-IG implementation.
"""
from __future__ import annotations

import numpy as np


def rank_nodes(model, records, steps=5):
    """Return signed discovery-only scores, ordered by layer, heads, then MLP.

    Native attention projection inputs represent concatenated head outputs.
    Their directional derivatives equal those of projected head contributions
    in real arithmetic because the output projection is linear. The shared
    output bias remains outside the head intervention units.
    """
    import torch

    records = tuple(records)
    if not records or not isinstance(steps, int) or steps < 1:
        raise ValueError("At least one discovery record and a positive integration count are required.")
    if not model.config.use_parallel_residual:
        raise ValueError("This proposal scorer expects native Pythia parallel residual blocks.")
    layers = tuple(model.gpt_neox.layers)
    heads = int(model.config.num_attention_heads)
    width = int(model.config.hidden_size)
    if width % heads:
        raise ValueError("The hidden width must partition into complete attention heads.")
    device = model.get_input_embeddings().weight.device
    parameters = tuple(model.parameters())
    parameter_flags = tuple(parameter.requires_grad for parameter in parameters)
    modules = tuple(model.modules())
    training_flags = tuple(module.training for module in modules)
    handles = []
    captured_heads, captured_mlps = {}, {}
    scores = np.zeros((len(layers), heads + 1), dtype=np.float64)

    def head_capture(index):
        def capture(module, args):
            captured_heads[index] = args[0]
        return capture

    def mlp_capture(index):
        def capture(module, args, output):
            captured_mlps[index] = output
        return capture

    def snapshots():
        if len(captured_heads) != len(layers) or len(captured_mlps) != len(layers):
            raise RuntimeError("The native forward did not visit every declared component.")
        return ([captured_heads[index].detach().clone() for index in range(len(layers))],
                [captured_mlps[index].detach().clone() for index in range(len(layers))])

    try:
        model.eval()
        for parameter in parameters:
            parameter.requires_grad_(False)
        for index, layer in enumerate(layers):
            handles.append(layer.attention.dense.register_forward_pre_hook(head_capture(index)))
            handles.append(layer.mlp.register_forward_hook(mlp_capture(index)))
        with torch.inference_mode(False):
            for record in records:
                clean_ids = torch.tensor([record["input_ids"]], device=device, dtype=torch.long)
                donor_ids = torch.tensor([record["donor_input_ids"]], device=device, dtype=torch.long)
                if clean_ids.shape != donor_ids.shape:
                    raise ValueError("Aligned recipient and donor token sequences are required.")
                labels = record["labels"]
                if len(labels) != 2 or labels[0] == labels[1]:
                    raise ValueError("Two distinct answer-token identities are required.")
                with torch.no_grad():
                    model(input_ids=clean_ids, use_cache=False)
                    clean_heads, clean_mlps = snapshots()
                    captured_heads.clear()
                    captured_mlps.clear()
                    model(input_ids=donor_ids, use_cache=False)
                    donor_heads, donor_mlps = snapshots()
                    embedding = model.get_input_embeddings()
                    clean_embeddings = embedding(clean_ids).detach()
                    donor_embeddings = embedding(donor_ids).detach()
                head_deltas = [donor - clean for donor, clean in zip(donor_heads, clean_heads)]
                mlp_deltas = [donor - clean for donor, clean in zip(donor_mlps, clean_mlps)]
                del clean_heads, donor_heads, clean_mlps, donor_mlps
                for integration_step in range(1, steps + 1):
                    captured_heads.clear()
                    captured_mlps.clear()
                    alpha = integration_step / steps
                    with torch.enable_grad():
                        interpolated = (donor_embeddings + alpha *
                                        (clean_embeddings - donor_embeddings)).detach().requires_grad_(True)
                        output = model(inputs_embeds=interpolated, use_cache=False)
                        contrast = output.logits[0, -1, labels[0]] - output.logits[0, -1, labels[1]]
                        tensors = [tensor for index in range(len(layers))
                                   for tensor in (captured_heads[index], captured_mlps[index])]
                        gradients = torch.autograd.grad(contrast, tensors)
                    for index in range(len(layers)):
                        head_gradient = gradients[2 * index].reshape(1, -1, heads, width // heads)
                        head_delta = head_deltas[index].reshape(1, -1, heads, width // heads)
                        values = (head_gradient * head_delta).sum(dim=(0, 1, 3))
                        scores[index, :heads] += values.detach().double().cpu().numpy()
                        scores[index, heads] += float((gradients[2 * index + 1] *
                                                      mlp_deltas[index]).sum().detach())
                    del output, contrast, tensors, gradients, interpolated
                    captured_heads.clear()
                    captured_mlps.clear()
        scores /= steps * len(records)
        if not np.isfinite(scores).all():
            raise ArithmeticError("Native node-gradient proposals contain nonfinite scores.")
        return scores.reshape(-1)
    finally:
        for handle in handles:
            handle.remove()
        captured_heads.clear()
        captured_mlps.clear()
        for parameter, flag in zip(parameters, parameter_flags):
            parameter.requires_grad_(flag)
        for module, flag in zip(modules, training_flags):
            module.training = flag

