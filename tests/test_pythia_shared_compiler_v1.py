"""Independent native qualification of bounded cross-intervention sharing."""
import pytest
import torch

from routing_aware_atos import pythia_compiler_v1 as baseline
from routing_aware_atos.pythia_shared_compiler_v1 import evaluate_shared
from test_pythia_compiler_v1 import donor_capture, hooks_and_modules, literal_logits, masks, model, tokens


@pytest.mark.parametrize("donor", ([1, 4, 2, 7], [1, 4, 2, 9], [3, 2, 5, 7],
                                   [1, 2, 5, 9], [1, 2, 5, 7]))
def test_shared_and_common_cache_control_match_every_native_mask(model, donor):
    recipient_ids = tokens(model, [1, 2, 5, 7])
    donor_ids = tokens(model, donor)
    bank = masks()
    capture = donor_capture(model, donor_ids)
    reference = torch.stack([literal_logits(model, recipient_ids, capture, mask) for mask in bank])
    context = baseline.prepare(model, recipient_ids, donor_ids, [3, 4])
    compiled = baseline.evaluate(context, bank, mode="compiled", batch=7, return_logits=True)
    torch.testing.assert_close(compiled["logits"], reference, atol=1e-10, rtol=1e-10)
    for batch in (3, 16):
        for sharing in (False, True):
            actual = evaluate_shared(context, bank, batch=batch, sharing=sharing, return_logits=True)
            torch.testing.assert_close(actual["logits"], reference, atol=1e-10, rtol=1e-10)
            expected = reference[:, 3] - reference[:, 4]
            torch.testing.assert_close(torch.as_tensor(actual["contrasts"], dtype=torch.float64),
                                       expected, atol=1e-10, rtol=1e-10)


def test_additional_work_reduction_excludes_common_first_block_cache(model):
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    control = evaluate_shared(context, masks(), batch=3, sharing=False)
    shared = evaluate_shared(context, masks(), batch=3, sharing=True)
    for result in (control, shared):
        assert result["counters"]["first_block_attention_evaluations"] == 1
        assert result["counters"]["first_block_mlp_token_rows"] == 3
    for work in ("attention_program_layers", "mlp_token_rows"):
        assert shared["counters"]["expanded_" + work] == control["counters"]["expanded_" + work]
        assert shared["counters"]["unique_" + work] < control["counters"]["unique_" + work]


def test_duplicate_masks_order_and_hidden_outputs_remain_consistent(model):
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    complete = masks()
    bank = [complete[index] for index in (63, 1, 0, 45, 1, 8, 63, 22, 0)]
    reference = baseline.evaluate(context, bank, mode="dense", batch=1,
                                  return_logits=True, return_hidden=True)
    for sharing in (False, True):
        actual = evaluate_shared(context, bank, batch=3, sharing=sharing,
                                 return_logits=True, return_hidden=True)
        torch.testing.assert_close(actual["logits"], reference["logits"], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(actual["final_query_states"], reference["final_query_states"],
                                   atol=1e-10, rtol=1e-10)
        assert actual["unique_programs"] == 6


def test_equal_activation_values_do_not_merge_distinct_structural_inputs(model):
    first = model.gpt_neox.layers[0]
    zeroed = (first.attention.dense.weight, first.attention.dense.bias,
              first.mlp.dense_4h_to_h.weight, first.mlp.dense_4h_to_h.bias)
    original = [parameter.detach().clone() for parameter in zeroed]
    try:
        with torch.no_grad():
            for parameter in zeroed:
                parameter.zero_()
        context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                                   tokens(model, [1, 4, 2, 9]), [3, 4])
        bank = [[True, False, False, True, False, True],
                [False, True, False, True, False, True]]
        result = evaluate_shared(context, bank, batch=16, sharing=True)
        # Both first-block outputs are zero, but the incoming histories differ.
        # One common first-block attention plus two distinct layer-1 evaluations.
        assert result["counters"]["unique_attention_program_layers"] == 3
        assert result["counters"]["unique_mlp_token_rows"] == 2
    finally:
        with torch.no_grad():
            for parameter, saved in zip(zeroed, original):
                parameter.copy_(saved)


def test_native_projection_is_restored_after_preprojection_failure(model):
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    original = [layer.attention.dense for layer in model.gpt_neox.layers]
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    hooks = hooks_and_modules(model)

    def fail(module, args):
        raise RuntimeError("controlled native preprojection failure")

    handle = model.gpt_neox.layers[0].attention.register_forward_pre_hook(fail)
    try:
        for sharing in (False, True):
            with pytest.raises(RuntimeError, match="controlled native preprojection failure"):
                evaluate_shared(context, [[True, False, True, True, False, True]], sharing=sharing)
            assert all(layer.attention.dense is dense
                       for layer, dense in zip(model.gpt_neox.layers, original))
    finally:
        handle.remove()
    assert hooks_and_modules(model) == hooks
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)


def test_cache_storage_is_bounded_independently_of_duplicate_bank_length(model):
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]),
                               tokens(model, [1, 4, 2, 9]), [3, 4])
    result = evaluate_shared(context, masks() * 16, batch=7, sharing=True)
    length, width = context.input_ids.shape[1], model.config.hidden_size
    layers = model.config.num_hidden_layers
    bound = (2 + 3 * layers) * length * width * context.embedding.element_size()
    assert result["plan_memory"]["peak_native_cache_bytes"] <= bound
    assert result["plan_memory"]["maximum_working_candidates"] == 7
    assert result["unique_programs"] == 64
    assert result["candidate_count"] == 1024

