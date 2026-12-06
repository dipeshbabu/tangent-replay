"""Selected-circuit full native vocabulary scores from a resident controller.

This accessor is deliberately bound to one reviewed, immutable controller
revision. It replays exactly one selected mask before reading its full native
normalized sequence. It never treats an untracked previous replay as current.
No Torch or CUDA binary is imported when this module is imported.
"""
from __future__ import annotations

import gc
import hashlib
import importlib
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CONTROLLER_SOURCE = "src/routing_aware_atos/pythia_conditional_bank_v3.py"
BOUND_SOURCES = {
    "src/routing_aware_atos/pythia_conditional_bank_v1.py": "bcdf58a6b3fa9edd2b3b5e5e792ac37fed4f7a2b9f666c8a6615c096720c6588",
    CONTROLLER_SOURCE: "4d776a9f2cf2ddeb1745c44afb2a11ccb65ddb24b367d48adf1d74b5cf408404",
    "src/routing_aware_atos/pythia_canonical_compiler_v1.py": "35641afccef135588b39bbfcc8d23b58126e6f8ad2c19dde685d82632d6656e0",
    "src/routing_aware_atos/pythia_compiler_v1.py": "c12a837a0fd77e5a885de12db0006783cdd9764325a7158846c5d88d91531b7a",
    "experiments/pythia_compiler_study/cuda_reference.py": "7f4871994c83ce68da260e4e2a77b55559eda1c72c7e4d261ce2007a876c0a01",
}
SNAPSHOT = "artifacts/pythia_selected_native_logits_v1/source_versions/" + BOUND_SOURCES[CONTROLLER_SOURCE] + ".py"
PROFILES = ("whole_core", "component_full", "if_skips")
ALLOWANCE = 16 * 1024**2


def source_binding(root=ROOT):
    root = Path(root)
    for name, expected in BOUND_SOURCES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("The selected-state accessor's exact native source binding changed: " + name)
    if hashlib.sha256((root / SNAPSHOT).read_bytes()).hexdigest() != BOUND_SOURCES[CONTROLLER_SOURCE]:
        raise ValueError("The preserved pre-accessor controller source changed.")
    return {"controller_module": "routing_aware_atos.pythia_conditional_bank_v3",
            "controller_class": "NativeConditionalBank", "sources": dict(BOUND_SOURCES),
            "preserved_controller_source": SNAPSHOT,
            "accessor_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "private_tensor": "_tensors['normalized']",
            "normalized_owner": "Original full-T gpt_neox output or original full-T final_layer_norm output"}


def selected_mask(mask, layers, heads):
    values = np.asarray(mask)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape != (1, layers * (heads + 1)) or not np.all((values == 0) | (values == 1)):
        raise ValueError("Exactly one binary selected mask with the native node count is required.")
    return np.ascontiguousarray(values, dtype=bool)


def validate_replay_result(result, mask, profile, layers, heads, token_rows):
    """Independently check measured branch metadata before reading native state."""
    values = selected_mask(mask, layers, heads)
    if profile not in PROFILES or token_rows < 1:
        raise ValueError("An admitted native profile and positive token count are required.")
    shaped = values.reshape(1, layers, heads + 1)
    attention = shaped[0, :, :heads].any(-1).astype(int).tolist() if profile == "if_skips" else [1] * layers
    mlp = shaped[0, :, heads].astype(int).tolist() if profile == "if_skips" else [1] * layers
    if (result.get("mode") != profile or result.get("candidate_count") != 1
            or result.get("candidate_iterations") != 1 or result.get("branch_counts_match") is not True
            or result.get("whole_core_calls") != int(profile == "whole_core")
            or result.get("readout_calls") != 1 or result.get("attention_calls_by_layer") != attention
            or result.get("mlp_calls_by_layer") != mlp):
        raise ValueError("The single selected replay did not execute its declared native branch schedule.")
    contrasts = np.asarray(result.get("contrasts"), dtype=np.float64)
    if contrasts.shape != (1,) or not np.isfinite(contrasts).all():
        raise ValueError("The selected replay omitted its finite complete contrast.")
    return values


def evaluate_selected(controller, mask):
    """Replay one winner and score its entire native [1,T,D] normalized sequence.

    The caller owns controller setup and closure. This clock includes the
    selected replay, full-sequence clone, original full-T output projection,
    full-vocabulary final-row delivery, synchronization and temporary cleanup.
    This helper remains unqualified until independent literal-reference tests
    pass on the actual checkpoint/profile. It does not alter the controller.
    """
    binding = source_binding()
    module = importlib.import_module(binding["controller_module"])
    if type(controller) is not module.NativeConditionalBank:
        raise TypeError("Only the exact source-bound v3 controller class is admitted; no duck-typed private fields.")
    if controller._closed or controller._metadata.get("requires_fresh_worker") or controller._capture_active:
        raise RuntimeError("Selected validation requires a live, healthy controller outside capture.")
    profile = controller._profile
    if profile not in PROFILES:
        raise ValueError("Unknown controller execution profile.")
    values = selected_mask(mask, controller._layers, controller._heads)
    controller._validate()
    torch, model, context = controller._torch, controller._model, controller._context
    if (str(torch.__version__) != "2.6.0+cu124" or torch.version.cuda != "12.4"
            or model.config._attn_implementation != "eager" or not model.config.use_parallel_residual
            or any(component.training for component in model.modules())
            or torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32
            or torch.backends.cudnn.allow_tf32 or torch.get_float32_matmul_precision() != "highest"
            or type(model.embed_out) is not torch.nn.Linear or "forward" in model.embed_out.__dict__):
        raise ValueError("The original eager full-T Linear FP32 native profile is required.")
    normalized = controller._tensors.get("normalized")
    token_rows, width, vocabulary = int(context.input_ids.shape[1]), model.config.hidden_size, model.config.vocab_size
    if (normalized is None or tuple(normalized.shape) != (1, token_rows, width)
            or normalized.dtype != torch.float32 or normalized.device.type != "cuda"
            or normalized.device != context.embedding.device or not normalized.is_contiguous()
            or tuple(normalized.stride()) != (token_rows * width, width, 1)):
        raise ValueError("The controller does not own the complete original contiguous native normalized sequence.")
    torch.cuda.synchronize(normalized.device)
    before = torch.cuda.memory_allocated(normalized.device)
    started = time.perf_counter()
    cloned = scores = packet = None
    try:
        replay = controller.evaluate(values)
        validate_replay_result(replay, values, profile, controller._layers, controller._heads, token_rows)
        controller._validate()
        with torch.inference_mode():
            # Read the original normalized operand after the sole completed mask;
            # an owned clone prevents a subsequent controller replay overwriting it.
            cloned = normalized.clone()
            scores = model.embed_out(cloned)
            if scores.shape != (1, token_rows, vocabulary) or scores.dtype != torch.float32:
                raise ValueError("Original full native output-projection geometry changed.")
            first, second = context.labels
            packet = torch.empty((1, vocabulary + 1), dtype=torch.float32, device=scores.device)
            packet[:, :vocabulary].copy_(scores[:, -1])
            packet[:, vocabulary].copy_(scores[:, -1, first] - scores[:, -1, second])
            host = packet.cpu()
        controller._validate()
    finally:
        cloned = scores = packet = None
        gc.collect()
        torch.cuda.synchronize(normalized.device)
    elapsed = time.perf_counter() - started
    after = torch.cuda.memory_allocated(normalized.device)
    logits = host[:, :vocabulary]
    finite = bool(np.isfinite(host.numpy()).all())
    return {"logits": logits, "contrasts": host[:, vocabulary].double().tolist(),
            "candidate_count": 1, "mode": profile, "native_full_vocabulary": True,
            "seconds": elapsed, "source_binding": binding,
            "mask_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
            "native_operand_shape": [1, token_rows, width], "native_score_shape": [1, token_rows, vocabulary],
            "selected_replay": {key: value for key, value in replay.items() if key not in ("logits", "contrasts")},
            "packed_replay_contrasts": replay["contrasts"],
            "before_allocated_bytes": before, "after_allocated_bytes": after,
            "temporary_restoration_passed": after <= before + ALLOWANCE,
            "state_restored": True, "finite": finite,
            "transport": {"additional_full_vocabulary_device_to_host_packets": 1,
                          "selected_replay_transport": replay.get("transport")},
            "clock": "Resident controller selected replay, native full-T state clone/output projection, full-vocabulary delivery and temporary cleanup; controller setup/closure charged separately",
            "independent_reference": False,
            "qualification_status": "Requires independent literal full-native output/argmax and resource qualification; no inherited checkpoint admission"}
