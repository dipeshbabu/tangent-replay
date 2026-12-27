"""Matched fixed-work diagnostic for the Phi-2 prefix rule and MLP packing."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import PhiConfig, PhiForCausalLM

from experiments.phi2_arc_protocol import MODEL_REVISION
from experiments.phi2_prefix_packing_inputs import load_model
from experiments.phi_compiler_study import (
    CudaOps,
    ParallelPhi,
    finish_request,
    make_context,
    numpy,
    save_json,
)
from tangent_replay.pythia_packed_compiler_v1 import evaluate_packed

PROFILES = ((False, False), (False, True), (True, False), (True, True))
TOLERANCE = 1e-4
RESTORATION_BYTES = 16 * 1024**2


def score(model, prompt, masks, prefix, packing, *, cuda=True):
    if cuda:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    ctx = make_context(model, prompt)
    if not prefix:
        ctx.first_difference = 0
    kwargs = {"batch": 128, "sharing": True, "pack_mlp": packing, "pack_readout": True}
    if cuda:
        with CudaOps(ctx) as eng:
            outcome = evaluate_packed(ctx, masks, operator_engine=eng, **kwargs)
        del eng
    else:
        outcome = evaluate_packed(ctx, masks, **kwargs)
    scores = numpy(torch.as_tensor(outcome["contrasts"])).copy()
    counters = {k: int(v) for k, v in outcome["counters"].items() if isinstance(v, (int, np.integer))}
    del outcome, ctx
    if cuda:
        seconds, delta = finish_request(start, before)
    else:
        seconds, delta = time.perf_counter() - start, 0
    return scores, counters, seconds, delta


def cpu_check():
    torch.manual_seed(2027)
    conf = PhiConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
    )
    conf._attn_implementation = "eager"
    model = ParallelPhi(PhiForCausalLM(conf).eval())
    prompt = {"input_ids": [1, 2, 3, 4], "donor_input_ids": [1, 2, 5, 4], "labels": [6, 7]}
    masks = np.random.default_rng(11).integers(0, 2, (19, 10), dtype=np.int8).astype(bool)
    scores = [score(model, prompt, masks, p, q, cuda=False) for p, q in PROFILES]
    errors = [float(np.max(np.abs(v[0].astype(np.float64) - scores[0][0]))) for v in scores]
    assert all(math.isfinite(v) and v <= TOLERANCE for v in errors), errors
    assert scores[0][1]["required_mlp_token_rows"] > scores[2][1]["required_mlp_token_rows"]
    print(
        f"CPU gate passed for all four schedules; maximum absolute difference {max(errors):.3g}.",
        flush=True,
    )


def run(model_path, bundle, directory):
    manifest = json.loads((bundle / "design.json").read_text(encoding="utf-8"))
    expected = {
        "exposed_inputs_development_diagnostic": (512, 2),
        "synthetic_operating_range_diagnostic": (64, 1),
    }
    assert (manifest["candidate_count"], manifest["repetitions"]) == expected[manifest["scope"]]
    assert len(manifest["prompts"]) == 8
    assert manifest["model_revision"] == MODEL_REVISION
    arrays = bundle / "inputs.npz"
    assert hashlib.sha256(arrays.read_bytes()).hexdigest() == manifest["arrays_sha256"]
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "design.json", manifest)
    started = time.perf_counter()
    model = load_model(model_path)
    torch.cuda.synchronize()
    save_json(
        directory / "device.json",
        {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "model_setup_seconds": time.perf_counter() - started,
            "source_commit": manifest["source_commit"],
            "model_revision": manifest["model_revision"],
        },
    )

    failed = False
    written = 0
    with np.load(arrays, allow_pickle=False) as data:
        record = manifest["prompts"][0]
        prefix_masks = data[f"masks_{record['group']}"][:16]
        prefix_ref = data[f"canonical_{record['group']}"][record["prompt_index"], :16]
        gate = []
        for mid, (prefix, packing) in enumerate(PROFILES):
            values, _, seconds, delta = score(model, record, prefix_masks, prefix, packing)
            difference = float(np.max(np.abs(values.astype(np.float64) - prefix_ref.astype(np.float64))))
            gate.append(
                {
                    "profile": mid,
                    "seconds": seconds,
                    "restoration_delta_bytes": delta,
                    "max_absolute_error": difference if math.isfinite(difference) else None,
                    "qualified": bool(
                        math.isfinite(difference) and difference <= TOLERANCE and delta <= RESTORATION_BYTES
                    ),
                }
            )
        save_json(directory / "preflight.json", gate)
        if not all(row["qualified"] for row in gate):
            raise ValueError("An RTX qualification case failed. The timed diagnostic did not start.")
        for case, record in enumerate(manifest["prompts"]):
            masks = data[f"masks_{record['group']}"]
            canonical = data[f"canonical_{record['group']}"][record["prompt_index"]]
            assert len(masks) == len(canonical) == manifest["candidate_count"]
            for rep in range(manifest["repetitions"]):
                ordered = list(np.roll(np.arange(len(PROFILES)), -case % len(PROFILES)))
                if rep % 2:
                    ordered.reverse()
                for mid in ordered:
                    prefix, packing = PROFILES[mid]
                    status = {
                        "case": case,
                        "rep": rep,
                        "profile": int(mid),
                        "prefix": prefix,
                        "packing": packing,
                        "qualified": False,
                    }
                    stem = directory / f"case{case:02d}-repeat{rep}-mode{mid}"
                    try:
                        values, counters, seconds, delta = score(model, record, masks, prefix, packing)
                        assert values.shape == canonical.shape
                        error = float(
                            np.max(np.abs(values.astype(np.float64) - canonical.astype(np.float64)))
                        )
                        status.update(
                            seconds=seconds,
                            restoration_delta_bytes=delta,
                            max_absolute_error=error if math.isfinite(error) else None,
                            qualified=bool(
                                math.isfinite(error) and error <= TOLERANCE and delta <= RESTORATION_BYTES
                            ),
                            counters=counters,
                        )
                        np.save(stem.with_suffix(".npy"), values, allow_pickle=False)
                    except Exception as exc:
                        status["error"] = f"{type(exc).__name__}: {exc}"
                        save_json(stem.with_suffix(".json"), status)
                        raise
                    save_json(stem.with_suffix(".json"), status)
                    print(json.dumps(status), flush=True)
                    failed |= not status["qualified"]
                    written += 1
    save_json(directory / "closure.json", {"requests": written, "all_qualified": not failed})
    if failed:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    if opts.cpu_check:
        cpu_check()
    else:
        if not all((opts.model, opts.bundle, opts.output)):
            parser.error("--model, --bundle, and --output are required for a GPU run")
        run(opts.model, opts.bundle, opts.output)


if __name__ == "__main__":
    main()
