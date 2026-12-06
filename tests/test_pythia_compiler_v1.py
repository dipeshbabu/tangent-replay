"""Independent native references for parallel Pythia intervention schedules."""
from itertools import product
import math
import os

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from routing_aware_atos import pythia_compiler_v1 as compiler


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(44118)
    config = GPTNeoXConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2,
        max_position_embeddings=32, rotary_pct=0.5,
        attention_dropout=0.0, hidden_dropout=0.0,
        use_parallel_residual=True, use_cache=False,
    )
    config._attn_implementation = "eager"
    value = GPTNeoXForCausalLM(config).eval().requires_grad_(False)
    value = value.to(device=os.environ.get("PYTHIA_TEST_DEVICE", "cpu"), dtype=torch.float64)
    with torch.no_grad():
        for name, parameter in value.named_parameters():
            if name.endswith("bias"):
                parameter.copy_(torch.linspace(-0.025, 0.045, parameter.numel(),
                                               device=parameter.device, dtype=parameter.dtype))
    return value


def tokens(model, values):
    return torch.tensor([values], device=model.device, dtype=torch.long)


def donor_capture(model, donor_ids):
    """Record native head vectors and MLP outputs without compiler helpers."""
    heads = {}
    mlps = {}
    handles = []
    for index, layer in enumerate(model.gpt_neox.layers):
        def capture_heads(module, args, index=index):
            heads[index] = args[0].detach().clone()

        def capture_mlp(module, args, output, index=index):
            mlps[index] = output.detach().clone()

        handles.append(layer.attention.dense.register_forward_pre_hook(capture_heads))
        handles.append(layer.mlp.register_forward_hook(capture_mlp))
    try:
        with torch.inference_mode():
            model(donor_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return heads, mlps


def literal_logits(model, recipient_ids, donor_values, mask):
    """Run the original whole model with literal, single-candidate hooks."""
    donor_heads, donor_mlps = donor_values
    heads = model.config.num_attention_heads
    width = model.config.hidden_size // heads
    handles = []
    for index, layer in enumerate(model.gpt_neox.layers):
        bits = mask[index * (heads + 1):(index + 1) * (heads + 1)]
        keep_heads = torch.as_tensor(bits[:heads], device=model.device).reshape(1, 1, heads, 1)
        saved_heads = donor_heads[index].reshape(1, -1, heads, width)

        def replace_heads(module, args, keep_heads=keep_heads, saved_heads=saved_heads):
            current = args[0]
            mixed = torch.where(keep_heads, current.reshape(1, -1, heads, width), saved_heads)
            return (mixed.reshape_as(current),)

        handles.append(layer.attention.dense.register_forward_pre_hook(replace_heads))
        if not bits[-1]:
            saved_mlp = donor_mlps[index]

            def replace_mlp(module, args, output, saved_mlp=saved_mlp):
                return saved_mlp

            handles.append(layer.mlp.register_forward_hook(replace_mlp))
    try:
        with torch.inference_mode():
            return model(recipient_ids, use_cache=False).logits[0, -1].detach().cpu()
    finally:
        for handle in handles:
            handle.remove()


def masks():
    return [list(bits) for bits in product((False, True), repeat=6)]


@pytest.mark.parametrize("donor", ([1, 4, 2, 7], [1, 4, 2, 9], [3, 2, 5, 7],
                                   [1, 2, 5, 9], [1, 2, 5, 7]))
def test_all_masks_match_independent_native_interventions(model, donor):
    recipient_ids = tokens(model, [1, 2, 5, 7])
    donor_ids = tokens(model, donor)
    donor_values = donor_capture(model, donor_ids)
    bank = masks()
    reference = torch.stack([literal_logits(model, recipient_ids, donor_values, mask) for mask in bank])
    context = compiler.prepare(model, recipient_ids, donor_ids, [3, 4])
    for mode in ("dense", "skip", "routing", "rows", "compiled", "prefix", "grouped", "serial"):
        actual = compiler.evaluate(context, bank, mode=mode, batch=7, return_logits=True)
        torch.testing.assert_close(actual["logits"], reference, atol=1e-10, rtol=1e-10)
        expected = reference[:, 3] - reference[:, 4]
        torch.testing.assert_close(torch.as_tensor(actual["contrasts"], dtype=torch.float64),
                                   expected, atol=1e-10, rtol=1e-10)


def test_candidate_permutation_duplicates_and_batch_shapes_preserve_outputs(model):
    clean = tokens(model, [1, 2, 5, 7])
    donor = tokens(model, [1, 4, 2, 9])
    original = masks()
    indices = [31, 0, 63, 12, 31, 8, 63, 1, 15]
    bank = [original[index] for index in indices]
    saved = donor_capture(model, donor)
    reference = torch.stack([literal_logits(model, clean, saved, mask) for mask in bank])
    context = compiler.prepare(model, clean, donor, [3, 4])
    for batch in (1, 3, 16):
        result = compiler.evaluate(context, bank, mode="compiled", batch=batch, return_logits=True)
        torch.testing.assert_close(result["logits"], reference, atol=1e-10, rtol=1e-10)


def test_parallel_branch_fixture_detects_a_serial_residual_update(model):
    ids = tokens(model, [1, 2, 5, 7])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits[0, -1].cpu()
    try:
        for layer in model.gpt_neox.layers:
            layer.use_parallel_residual = False
        with torch.inference_mode():
            changed = model(ids, use_cache=False).logits[0, -1].cpu()
    finally:
        for layer in model.gpt_neox.layers:
            layer.use_parallel_residual = True
    assert float((expected - changed).abs().max()) > 1e-8


def test_excluded_modules_are_skipped_and_last_attention_boundary_is_correct(model):
    clean = tokens(model, [1, 2, 5, 7])
    donor = tokens(model, [1, 4, 2, 7])
    context = compiler.prepare(model, clean, donor, [3, 4])
    attention_calls = [[], []]
    mlp_rows = [[], []]
    handles = []
    for index, layer in enumerate(model.gpt_neox.layers):
        def record_attention(module, args, index=index):
            attention_calls[index].append(args[0].shape[0])

        def record_mlp(module, args, index=index):
            mlp_rows[index].append(math.prod(args[0].shape[:-1]))

        handles.append(layer.attention.register_forward_pre_hook(record_attention))
        handles.append(layer.mlp.register_forward_pre_hook(record_mlp))
    try:
        # One retained MLP at layer 0 and one retained attention at layer 1.
        bank = [[False, False, True, False, False, False],
                [False, False, False, True, False, False],
                [False, False, False, False, False, False]]
        compiler.evaluate(context, bank, mode="compiled", batch=8)
        assert attention_calls == [[], [1]]
        assert mlp_rows == [[1], []]
        attention_calls[0].clear()
        attention_calls[1].clear()
        mlp_rows[0].clear()
        mlp_rows[1].clear()
        # A future retained attention keeps every non-prefix layer-0 MLP row live.
        compiler.evaluate(context, [[False, False, True, True, False, False]],
                          mode="compiled", batch=8)
        assert mlp_rows == [[3], []]
    finally:
        for handle in handles:
            handle.remove()


def hooks_and_modules(model):
    return [(id(module), tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
            for module in model.modules()]


def test_exception_restores_transient_hooks_and_model_state(model):
    context = compiler.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    before = hooks_and_modules(model)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    def controlled_failure(module, args):
        raise RuntimeError("controlled native MLP failure")

    handle = model.gpt_neox.layers[0].mlp.register_forward_pre_hook(controlled_failure)
    try:
        with pytest.raises(RuntimeError, match="controlled native MLP failure"):
            compiler.evaluate(context, [[True, False, True, False, True, True]],
                              mode="compiled", batch=1)
    finally:
        handle.remove()
    assert hooks_and_modules(model) == before
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)

