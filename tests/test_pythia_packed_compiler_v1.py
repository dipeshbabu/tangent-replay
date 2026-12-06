"""Exact native FP32 qualification for causal rows in fixed-T packets."""
from itertools import product
import math

import numpy as np
import pytest
import torch

from routing_aware_atos import pythia_compiler_v1 as baseline
from routing_aware_atos.pythia_packed_compiler_v1 import evaluate_packed
from test_pythia_canonical_compiler_v1 import canonical_model
from test_pythia_compiler_v1 import donor_capture, hooks_and_modules, literal_logits, masks, tokens


@pytest.mark.parametrize("donor", ([1, 4, 2, 7], [1, 4, 2, 9], [3, 2, 5, 7],
                                   [1, 2, 5, 9], [1, 2, 5, 7]))
def test_all_masks_boundaries_slabs_and_ablations_match_native_fp32(canonical_model, donor):
    model = canonical_model
    recipient = tokens(model, [1, 2, 5, 7])
    donor_ids = tokens(model, donor)
    bank = masks()
    captured = donor_capture(model, donor_ids)
    expected = torch.stack([literal_logits(model, recipient, captured, mask) for mask in bank])
    context = baseline.prepare(model, recipient, donor_ids, [3, 4])
    for slab, sharing, pack_mlp, pack_readout in product((1, 3, 16), (False, True), (False, True), (False, True)):
        actual = evaluate_packed(context, bank, batch=slab, sharing=sharing,
                                 pack_mlp=pack_mlp, pack_readout=pack_readout, return_logits=True)
        torch.testing.assert_close(actual["logits"], expected, atol=0, rtol=0)
        torch.testing.assert_close(torch.as_tensor(actual["contrasts"], dtype=torch.float32),
                                   expected[:, 3] - expected[:, 4], atol=0, rtol=0)


def test_every_native_matrix_operation_keeps_one_candidate_and_original_tokens(canonical_model):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]), tokens(model, [1, 4, 2, 9]), [3, 4])
    shapes, handles = [], []
    modules = [model.embed_out, model.gpt_neox.final_layer_norm]
    for block in model.gpt_neox.layers:
        modules.extend((block.input_layernorm, block.post_attention_layernorm, block.mlp,
                        block.attention.query_key_value, block.attention.dense))
    for module in modules:
        handles.append(module.register_forward_pre_hook(lambda native, args: shapes.append(tuple(args[0].shape))))
    try:
        for pack_mlp, pack_readout in product((False, True), repeat=2):
            evaluate_packed(context, masks(), batch=16, pack_mlp=pack_mlp, pack_readout=pack_readout)
    finally:
        for handle in handles:
            handle.remove()
    assert shapes and all(shape == (1, 4, 8) for shape in shapes)


def test_common_root_is_equal_and_packing_has_separate_physical_work_counts(canonical_model):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]), tokens(model, [1, 4, 2, 9]), [3, 4])
    control = evaluate_packed(context, masks(), batch=16, sharing=False)
    shared = evaluate_packed(context, masks(), batch=16, sharing=True)
    unpacked = evaluate_packed(context, masks(), batch=16, sharing=True, pack_mlp=False, pack_readout=False)
    for result in (control, shared, unpacked):
        count = result["counters"]
        assert count["first_block_attention_evaluations"] == 1
        assert count["first_block_mlp_token_rows"] == 3
        assert count["first_block_mlp_physical_rows"] == 4
        assert count["required_mlp_token_rows"] == count["unique_mlp_token_rows"] + count["mlp_cached_rows"]
        assert count["physical_mlp_token_rows"] == 4 * count["mlp_native_calls"]
        assert count["required_readout_rows"] == 64
    assert shared["counters"]["unique_mlp_token_rows"] < control["counters"]["unique_mlp_token_rows"]
    assert shared["counters"]["attention_program_layers"] < control["counters"]["attention_program_layers"]
    assert shared["counters"]["physical_mlp_token_rows"] < unpacked["counters"]["physical_mlp_token_rows"]
    assert shared["counters"]["readout_native_calls"] == math.ceil(64 / 4)
    assert unpacked["counters"]["readout_native_calls"] == 64


def test_unpacked_control_omits_unused_final_state_storage(canonical_model, monkeypatch):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]), tokens(model, [1, 4, 2, 9]), [3, 4])
    allocations = []
    original_empty = torch.empty

    def record_empty(*args, **kwargs):
        shape = args[0] if args and isinstance(args[0], (tuple, list)) else args
        allocations.append(tuple(shape))
        return original_empty(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", record_empty)
        control = evaluate_packed(context, masks(), batch=16, pack_mlp=False,
                                  pack_readout=False, return_hidden=False, return_logits=True)
    assert (64, model.config.hidden_size) not in allocations
    assert control["plan_memory"]["normalized_final_state_bytes"] == 0
    with_hidden = evaluate_packed(context, masks(), batch=16, pack_mlp=False,
                                  pack_readout=False, return_hidden=True, return_logits=True)
    assert with_hidden["plan_memory"]["normalized_final_state_bytes"] == 64 * model.config.hidden_size * 4
    torch.testing.assert_close(control["logits"], with_hidden["logits"], atol=0, rtol=0)


def test_optional_operator_engine_routes_all_primitives_and_preserves_eager_results(canonical_model):
    from routing_aware_atos.pythia_canonical_compiler_v1 import _preprojection, _project

    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]), tokens(model, [1, 4, 2, 9]), [3, 4])

    class EagerEngine:
        def __init__(self):
            self.calls = {name: 0 for name in ("validate", "preprojection", "project", "mlp", "normalize", "readout")}

        def validate(self, supplied):
            assert supplied is context
            self.calls["validate"] += 1

        def preprojection(self, layer, residual):
            self.calls["preprojection"] += 1
            return _preprojection(context, model.gpt_neox.layers[layer], residual)

        def project(self, layer, vectors, mask):
            self.calls["project"] += 1
            return _project(context, model.gpt_neox.layers[layer], vectors, mask, layer)

        def mlp(self, layer, packet):
            self.calls["mlp"] += 1
            block = model.gpt_neox.layers[layer]
            return block.mlp(block.post_attention_layernorm(packet))

        def normalize(self, packet):
            self.calls["normalize"] += 1
            return model.gpt_neox.final_layer_norm(packet)

        def readout(self, packet):
            self.calls["readout"] += 1
            return model.embed_out(packet)

    for sharing, pack_mlp, pack_readout in product((False, True), repeat=3):
        engine = EagerEngine()
        expected = evaluate_packed(context, masks(), batch=16, sharing=sharing, pack_mlp=pack_mlp,
                                   pack_readout=pack_readout, return_logits=True, return_hidden=True)
        actual = evaluate_packed(context, masks(), batch=16, sharing=sharing, pack_mlp=pack_mlp,
                                 pack_readout=pack_readout, return_logits=True, return_hidden=True,
                                 operator_engine=engine)
        torch.testing.assert_close(actual["logits"], expected["logits"], atol=0, rtol=0)
        torch.testing.assert_close(actual["final_query_states"], expected["final_query_states"], atol=0, rtol=0)
        assert actual["counters"] == expected["counters"]
        assert engine.calls["validate"] == 2
        assert all(engine.calls[name] > 0 for name in ("preprojection", "project", "mlp", "normalize", "readout"))


def test_duplicate_order_hidden_states_and_compact_cache_bounds(canonical_model):
    model = canonical_model
    clean, donor = tokens(model, [1, 2, 5, 7]), tokens(model, [1, 4, 2, 9])
    context = baseline.prepare(model, clean, donor, [3, 4])
    complete = masks()
    bank = [complete[index] for index in (63, 0, 45, 1, 63, 22, 0)]
    saved = donor_capture(model, donor)
    expected = torch.stack([literal_logits(model, clean, saved, mask) for mask in bank])
    with torch.inference_mode():
        clean_hidden = model(clean, use_cache=False, output_hidden_states=True).hidden_states[-1][0, -1].cpu()
    for sharing in (False, True):
        result = evaluate_packed(context, bank, batch=3, sharing=sharing, return_logits=True, return_hidden=True)
        torch.testing.assert_close(result["logits"], expected, atol=0, rtol=0)
        torch.testing.assert_close(result["final_query_states"][0], clean_hidden, atol=0, rtol=0)
        assert result["unique_programs"] == 5
        assert result["plan_memory"]["maximum_working_candidates"] == 3
        assert result["plan_memory"]["largest_mlp_cached_row_storage_bytes"] <= 8 * 4
        assert result["plan_memory"]["peak_native_cache_bytes"] <= 3 * 2 * 4 * 8 * 4
        assert result["plan_memory"]["remaining_native_cache_bytes"] == 0


def test_inactive_modules_are_skipped_and_readouts_pack_across_candidates(canonical_model):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]), tokens(model, [1, 4, 2, 9]), [3, 4])
    bank = [[True, False, False, False, False, True],
            [False, True, False, False, False, True]]
    attention, mlp, readouts, handles = [0, 0], [0, 0], [], []
    for index, block in enumerate(model.gpt_neox.layers):
        def count_attention(module, args, index=index):
            attention[index] += 1
        def count_mlp(module, args, index=index):
            mlp[index] += 1
        handles.append(block.attention.register_forward_pre_hook(count_attention))
        handles.append(block.mlp.register_forward_pre_hook(count_mlp))
    handles.append(model.embed_out.register_forward_pre_hook(lambda native, args: readouts.append(tuple(args[0].shape))))
    try:
        result = evaluate_packed(context, bank, batch=3)
    finally:
        for handle in handles:
            handle.remove()
    assert attention == [1, 0]
    assert mlp == [0, 1]
    assert readouts == [(1, 4, 8)]
    assert result["counters"]["physical_mlp_token_rows"] == 4
    assert result["counters"]["required_mlp_token_rows"] == 2


def test_failure_restores_projection_hooks_and_model_state(canonical_model):
    model = canonical_model
    context = baseline.prepare(model, tokens(model, [1, 2, 5, 7]), tokens(model, [1, 4, 2, 9]), [3, 4])
    original = [block.attention.dense for block in model.gpt_neox.layers]
    before = hooks_and_modules(model)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    def fail(native, args):
        raise RuntimeError("Controlled packed native attention failure")

    handle = model.gpt_neox.layers[0].attention.register_forward_pre_hook(fail)
    try:
        for sharing in (False, True):
            with pytest.raises(RuntimeError, match="Controlled packed"):
                evaluate_packed(context, [[True, False, True, False, True, True]], batch=3, sharing=sharing)
            assert all(block.attention.dense is projection for block, projection in zip(model.gpt_neox.layers, original))
    finally:
        handle.remove()
    assert hooks_and_modules(model) == before
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)


@pytest.mark.parametrize("batch", (0, -1, 1.5))
def test_invalid_slab_sizes_are_rejected(canonical_model, batch):
    context = baseline.prepare(canonical_model, tokens(canonical_model, [1, 2, 5, 7]),
                               tokens(canonical_model, [1, 4, 2, 9]), [3, 4])
    with pytest.raises(ValueError, match="slab"):
        evaluate_packed(context, masks(), batch=batch)


def test_nonbinary_masks_are_rejected(canonical_model):
    context = baseline.prepare(canonical_model, tokens(canonical_model, [1, 2, 5, 7]),
                               tokens(canonical_model, [1, 4, 2, 9]), [3, 4])
    with pytest.raises(ValueError, match="binary"):
        evaluate_packed(context, np.full((1, 6), 2))
