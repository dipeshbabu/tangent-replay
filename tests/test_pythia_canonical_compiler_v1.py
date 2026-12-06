"""Exact FP32 native references for canonical-shape structural sharing."""
import os

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from routing_aware_atos import pythia_compiler_v1 as baseline
from routing_aware_atos.pythia_canonical_compiler_v1 import evaluate_canonical
from test_pythia_compiler_v1 import donor_capture, hooks_and_modules, literal_logits, masks, tokens


@pytest.fixture(scope="module")
def canonical_model():
    torch.manual_seed(761119)
    config = GPTNeoXConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2,
        max_position_embeddings=32, rotary_pct=0.5,
        attention_dropout=0.0, hidden_dropout=0.0,
        use_parallel_residual=True, use_cache=False,
    )
    config._attn_implementation = "eager"
    model = GPTNeoXForCausalLM(config).eval().requires_grad_(False)
    model = model.to(device=os.environ.get("PYTHIA_TEST_DEVICE", "cpu"), dtype=torch.float32)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("bias"):
                parameter.copy_(torch.linspace(-0.031, 0.047, parameter.numel(),
                                               device=parameter.device, dtype=parameter.dtype))
    return model


@pytest.mark.parametrize("donor", ([1, 4, 2, 7], [1, 4, 2, 9], [3, 2, 5, 7],
                                   [1, 2, 5, 9], [1, 2, 5, 7]))
def test_every_mask_matches_original_native_fp32_exactly(canonical_model, donor):
    model = canonical_model
    recipient = tokens(model, [1, 2, 5, 7])
    donor_ids = tokens(model, donor)
    bank = masks()
    captured = donor_capture(model, donor_ids)
    expected = torch.stack([literal_logits(model, recipient, captured, mask) for mask in bank])
    context = baseline.prepare(model, recipient, donor_ids, [3, 4])
    for sharing in (False, True):
        actual = evaluate_canonical(context, bank, sharing=sharing, return_logits=True)
        torch.testing.assert_close(actual["logits"], expected, atol=0, rtol=0)
        torch.testing.assert_close(torch.as_tensor(actual["contrasts"], dtype=torch.float32),
                                   expected[:, 3] - expected[:, 4], atol=0, rtol=0)


def test_common_root_and_additional_sharing_have_distinct_work_counts(canonical_model):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    control = evaluate_canonical(context, masks(), sharing=False)
    shared = evaluate_canonical(context, masks(), sharing=True)
    for result in (control, shared):
        assert result["counters"]["first_block_attention_evaluations"] == 1
        assert result["counters"]["first_block_mlp_token_rows"] == 4
        assert result["counters"]["full_sequence_readout_calls"] == 64
    for name in ("attention_program_layers", "mlp_token_rows"):
        assert control["counters"]["expanded_" + name] == shared["counters"]["expanded_" + name]
        assert shared["counters"]["unique_" + name] < control["counters"]["unique_" + name]


def test_every_retained_operation_and_readout_preserves_full_token_geometry(canonical_model):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    shapes = []
    handles = []
    modules = [model.embed_out, model.gpt_neox.final_layer_norm]
    for block in model.gpt_neox.layers:
        modules.extend((block.input_layernorm, block.post_attention_layernorm, block.mlp))
    for module in modules:
        handles.append(module.register_forward_pre_hook(lambda module, args: shapes.append(tuple(args[0].shape))))
    try:
        for sharing in (False, True):
            evaluate_canonical(context, [[True, False, True, False, True, True], [True] * 6], sharing=sharing)
    finally:
        for handle in handles:
            handle.remove()
    assert shapes and all(shape == (1, 4, 8) for shape in shapes)


def test_duplicates_order_and_full_sequence_hidden_state_are_exact(canonical_model):
    model = canonical_model
    clean = tokens(model, [1, 2, 5, 7])
    donor = tokens(model, [1, 4, 2, 9])
    context = baseline.prepare(model, clean, donor, [3, 4])
    complete = masks()
    bank = [complete[index] for index in (63, 0, 45, 1, 63, 22, 0)]
    capture = donor_capture(model, donor)
    expected = torch.stack([literal_logits(model, clean, capture, mask) for mask in bank])
    with torch.inference_mode():
        hidden = model(clean, use_cache=False, output_hidden_states=True).hidden_states[-1][0, -1].cpu()
    for sharing in (False, True):
        result = evaluate_canonical(context, bank, sharing=sharing, return_logits=True, return_hidden=True)
        torch.testing.assert_close(result["logits"], expected, atol=0, rtol=0)
        torch.testing.assert_close(result["final_query_states"][0], hidden, atol=0, rtol=0)
        assert result["unique_programs"] == 5


def test_exception_restores_native_projection_and_state(canonical_model):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    projections = [block.attention.dense for block in model.gpt_neox.layers]
    hooks = hooks_and_modules(model)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    def failure(module, args):
        raise RuntimeError("controlled canonical attention failure")

    handle = model.gpt_neox.layers[0].attention.register_forward_pre_hook(failure)
    try:
        for sharing in (False, True):
            with pytest.raises(RuntimeError, match="controlled canonical attention failure"):
                evaluate_canonical(context, [[True, False, True, True, False, True]], sharing=sharing)
            assert all(block.attention.dense is projection
                       for block, projection in zip(model.gpt_neox.layers, projections))
    finally:
        handle.remove()
    assert hooks_and_modules(model) == hooks
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)


def test_cache_is_bounded_and_candidate_batching_is_rejected(canonical_model):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    result = evaluate_canonical(context, masks() * 16, sharing=True)
    bound = 3 * model.config.num_hidden_layers * context.embedding.numel() * context.embedding.element_size()
    assert result["plan_memory"]["peak_native_cache_bytes"] <= bound
    assert result["plan_memory"]["maximum_working_candidates"] == 1
    assert result["candidate_count"] == 1024 and result["unique_programs"] == 64
    with pytest.raises(ValueError, match="batch one"):
        evaluate_canonical(context, masks(), batch=2)
