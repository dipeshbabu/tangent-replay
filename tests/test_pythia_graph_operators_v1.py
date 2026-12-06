"""Independent native FP32 checks for lazy fixed-geometry CUDA operators."""
from itertools import product
import os

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from experiments.pythia_compiler_study.cuda_reference import NativeMaskScalarAdapter
from routing_aware_atos import pythia_compiler_v1 as baseline
from routing_aware_atos import pythia_graph_operators_v1 as graphs
from routing_aware_atos.pythia_canonical_compiler_v1 import _preprojection, _project
from routing_aware_atos.pythia_packed_compiler_v1 import evaluate_packed
from test_pythia_compiler_v1 import donor_capture, hooks_and_modules, literal_logits, masks, tokens


@pytest.fixture(scope="module")
def graph_model():
    if os.environ.get("PYTHIA_TEST_DEVICE", "cpu") != "cuda" or not torch.cuda.is_available():
        pytest.skip("The operator graph contract requires the coordinated CUDA worker.")
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.get_float32_matmul_precision())
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(761119)
    config = GPTNeoXConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2,
        max_position_embeddings=32, rotary_pct=0.5,
        attention_dropout=0.0, hidden_dropout=0.0,
        use_parallel_residual=True, use_cache=False,
    )
    config._attn_implementation = "eager"
    model = GPTNeoXForCausalLM(config).eval().requires_grad_(False).to("cuda", dtype=torch.float32)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("bias"):
                parameter.copy_(torch.linspace(-0.031, 0.047, parameter.numel(),
                                               device=parameter.device, dtype=parameter.dtype))
    yield model
    del model
    torch.set_float32_matmul_precision(previous[2])
    torch.backends.cuda.matmul.allow_tf32 = previous[0]
    torch.backends.cudnn.allow_tf32 = previous[1]


def prepared(model, donor=(1, 4, 2, 9)):
    return baseline.prepare(model, tokens(model, [1, 2, 5, 7]), tokens(model, donor), [3, 4])


@pytest.mark.parametrize("donor", ([1, 4, 2, 9], [1, 2, 5, 9]))
def test_packed_graph_backend_all_masks_match_literal_original_fp32(graph_model, donor):
    model = graph_model
    context = prepared(model, donor)
    recorded = donor_capture(model, context.donor_ids)
    bank = masks()
    expected = torch.stack([literal_logits(model, context.input_ids, recorded, mask) for mask in bank])
    before = hooks_and_modules(model)
    with graphs.GraphOperatorEngine(context, isolated_worker=True) as engine:
        for sharing, pack_mlp, pack_readout in product((False, True), repeat=3):
            actual = evaluate_packed(context, bank, batch=16, sharing=sharing,
                                     pack_mlp=pack_mlp, pack_readout=pack_readout,
                                     return_logits=True, return_hidden=True, operator_engine=engine)
            torch.testing.assert_close(actual["logits"], expected, atol=0, rtol=0)
            torch.testing.assert_close(torch.as_tensor(actual["contrasts"], dtype=torch.float32),
                                       expected[:, 3] - expected[:, 4], atol=0, rtol=0)
        metadata = engine.metadata
        assert metadata["graph_count"] == 3 * model.config.num_hidden_layers + 2
        assert metadata["graph_replays"] == metadata["output_clones"]
        assert all(record["input_shape"] == [1, 4, 8] for record in metadata["captures"])
        assert all(record["input_stride"] == [32, 8, 1] for record in metadata["captures"])
        assert metadata["owned_static_tensor_bytes"] > 0
    assert hooks_and_modules(model) == before
    assert engine.metadata["workspace_cleanup"]["cleared"]
    assert engine.metadata["graph_count"] == 0
    assert engine.metadata["owned_static_tensor_bytes"] == 0


def test_consecutive_native_calls_dynamic_masks_and_owned_output_lifetimes(graph_model):
    model = graph_model
    context = prepared(model)
    values = [context.embedding.clone(), context.embedding.clone() + 0.017]
    block = model.gpt_neox.layers[1]
    expected = []
    with torch.inference_mode():
        for value, mask in zip(values, ([True, False], [False, True])):
            vectors = _preprojection(context, block, value)
            projected = _project(context, block, vectors, mask, 1)
            mlp = block.mlp(block.post_attention_layernorm(value))
            normalized = model.gpt_neox.final_layer_norm(value)
            readout = model.embed_out(normalized)
            expected.append((vectors, projected, mlp, normalized, readout))
    before = hooks_and_modules(model)
    with graphs.GraphOperatorEngine(context, isolated_worker=True) as engine:
        outputs = []
        for index, value in enumerate(values):
            vectors = engine.preprojection(1, value)
            projected = engine.project(1, vectors, [index == 0, index == 1])
            mlp = engine.mlp(1, value)
            normalized = engine.normalize(value)
            outputs.append((vectors, projected, mlp, normalized, engine.readout(normalized)))
        # Compare the first results only after later replays overwrote statics.
        for actual, reference in zip(outputs, expected):
            for result, target in zip(actual, reference):
                torch.testing.assert_close(result, target, atol=0, rtol=0)
        for first, second in zip(outputs[0], outputs[1]):
            assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
        for actual in outputs:
            for value in actual:
                assert all(value.untyped_storage().data_ptr() != slot["output"].untyped_storage().data_ptr()
                           for slot in engine._graphs.values())
    assert hooks_and_modules(model) == before
    # Closing an engine also cannot invalidate its returned tensors.
    torch.testing.assert_close(outputs[0][4], expected[0][4], atol=0, rtol=0)


def test_two_same_model_engines_tolerate_nested_adapter_bindings_and_cleanup(graph_model):
    model = graph_model
    first_context = prepared(model)
    second_context = prepared(model, (3, 2, 5, 7))
    before = hooks_and_modules(model)
    first = graphs.GraphOperatorEngine(first_context, isolated_worker=True)
    second = graphs.GraphOperatorEngine(second_context, isolated_worker=True)
    try:
        with NativeMaskScalarAdapter(model):
            first.validate(first_context)
            expected_bindings = tuple(block.attention.__dict__.get("_attn") for block in model.gpt_neox.layers)
            a = first.preprojection(0, first_context.embedding)
            with NativeMaskScalarAdapter(model):
                second.validate(second_context)
                b = second.preprojection(0, second_context.embedding)
                first.validate(first_context)
            assert tuple(block.attention.__dict__.get("_attn") for block in model.gpt_neox.layers) == expected_bindings
        a_saved = a.clone()
        second.close()
        assert second.metadata["workspace_cleanup"]["deferred"]
        assert not second.metadata["workspace_cleanup"]["cleared"]
        first.validate(first_context)
        first.preprojection(0, first_context.embedding)
        torch.testing.assert_close(a, a_saved, atol=0, rtol=0)
        assert torch.isfinite(b).all()
    finally:
        second.close()
        first.close()
    assert first.metadata["workspace_cleanup"]["cleared"]
    assert hooks_and_modules(model) == before


def test_failed_attention_capture_restores_projection_bindings_and_state(graph_model):
    model = graph_model
    context = prepared(model)
    projection = model.gpt_neox.layers[0].attention.dense
    before = hooks_and_modules(model)
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}

    def fail(module, args):
        raise RuntimeError("controlled graph operator warmup failure")

    handle = model.gpt_neox.layers[0].attention.register_forward_pre_hook(fail)
    engine = graphs.GraphOperatorEngine(context, isolated_worker=True)
    try:
        with pytest.raises(RuntimeError, match="controlled graph operator"):
            engine.preprojection(0, context.embedding)
        assert model.gpt_neox.layers[0].attention.dense is projection
        assert engine.metadata["graph_count"] == 0
    finally:
        engine.close()
        handle.remove()
    assert hooks_and_modules(model) == before
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)


def test_profile_context_geometry_and_model_mutation_are_rejected(graph_model):
    model = graph_model
    context = prepared(model)
    with graphs.GraphOperatorEngine(context, isolated_worker=True) as engine:
        with pytest.raises(ValueError, match="original"):
            engine.mlp(0, context.embedding[:, -1:])
        with pytest.raises(ValueError, match="head"):
            engine.project(0, context.embedding, [True])
        with pytest.raises(ValueError, match="layer"):
            engine.mlp(-1, context.embedding)
        with pytest.raises(ValueError, match="different"):
            engine.validate(prepared(model))
        hook = model.embed_out.register_forward_pre_hook(lambda module, args: None)
        try:
            with pytest.raises(RuntimeError, match="model parameters"):
                engine.validate()
        finally:
            hook.remove()
        engine.validate()
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.normalize(context.embedding)


def test_complete_prepare_captures_anchors_once_and_counts_setup(graph_model, monkeypatch):
    calls = []
    original = baseline.prepare

    def capture_once(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(baseline, "prepare", capture_once)
    with graphs.prepare(graph_model, [1, 2, 5, 7], [1, 4, 2, 9], [3, 4], isolated_worker=True) as engine:
        assert calls == [1]
        assert engine.metadata["native_anchor_forward_calls"] == 2
        assert engine.metadata["preparation_seconds"] > 0
        assert engine.metadata["graph_count"] == 0


def test_global_pre_capture_cleanup_occurs_once_and_capture_restores_current_stream(graph_model, monkeypatch):
    context = prepared(graph_model)
    counts = {"empty_cache": 0, "collect": 0}
    original_empty_cache = torch.cuda.empty_cache
    original_collect = graphs.gc.collect
    original_stream = torch.cuda.current_stream()

    def empty_cache_once():
        counts["empty_cache"] += 1
        return original_empty_cache()

    def counted_collect():
        counts["collect"] += 1
        return original_collect()

    def reject_high_level_capture(*args, **kwargs):
        raise AssertionError("Per-operator capture must not repeat the high-level global cleanup.")

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache_once)
    monkeypatch.setattr(graphs.gc, "collect", counted_collect)
    monkeypatch.setattr(torch.cuda, "graph", reject_high_level_capture)
    with graphs.GraphOperatorEngine(context, isolated_worker=True) as engine:
        evaluate_packed(context, masks(), batch=16, operator_engine=engine)
        assert engine.metadata["graph_count"] == 8
        assert counts["empty_cache"] == 1
        # Engine precleanup plus one public scalar adapter close, independent
        # of graph count. Engine close has not yet happened at this point.
        assert counts["collect"] == 2
        assert torch.cuda.current_stream() == original_stream
    assert counts["empty_cache"] == 1
    assert counts["collect"] == 3
    assert torch.cuda.current_stream() == original_stream
