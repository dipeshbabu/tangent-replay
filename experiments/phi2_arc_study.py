"""Execute the frozen ARC assignment with the qualified Phi-2 rerank driver."""

import argparse
import json
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.phi2_arc_protocol import (
    MODEL_REVISION,
    TOKENIZER_SHA256,
    validate_assignment,
)
from experiments.phi2_budget_study import CHUNK
from experiments.phi2_selection_rerank_protocol import (
    CAP,
    DEADLINE,
    DENSITY,
    PROFILES,
    SEARCH_DEADLINE,
    SHORTLIST,
)
from experiments.phi2_selection_rerank_study import audit_pair, production
from experiments.phi_compiler_study import (
    RESTORATION_ALLOWANCE,
    TOLERANCE,
    ParallelPhi,
    save_json,
)
from experiments.pythia_compiler_study.inputs import digest, seed_for


def event(output, kind, **fields):
    entry = {"event": kind, "utc": datetime.now(UTC).isoformat(), **fields}
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")


def run_pair(model, tracer, group, root, output, phase):
    group_number = group["group"]
    order = (group["first_arm"], 1 - group["first_arm"])
    seed = seed_for("phi2-arc-fidelity-v1", phase, group_number)
    timed = {}
    for arm in order:
        start = time.perf_counter()
        event(root, "request_started", phase=phase, group=group_number, arm=arm)
        try:
            timed[arm] = production(
                model, tracer, group, arm, seed, output, f"group-{group_number:02d}-arm-{arm}"
            )
        finally:
            event(
                root,
                "request_ended",
                phase=phase,
                group=group_number,
                arm=arm,
                external_seconds=time.perf_counter() - start,
                saved=arm in timed,
            )
    start = time.perf_counter()
    event(root, "reference_started", phase=phase, group=group_number)
    try:
        audit_pair(model, tracer, group, timed, output)
    finally:
        event(
            root,
            "reference_ended",
            phase=phase,
            group=group_number,
            external_seconds=time.perf_counter() - start,
        )
    receipt = json.loads((output / f"group-{group_number:02d}-audit.json").read_bytes())
    return all(receipt["arms"][str(arm)]["qualified"] for arm in (0, 1))


def run_development(model, assignment, output):
    with torch.inference_mode(), output.open("x", encoding="utf-8") as stream:
        for row in assignment["rows"]:
            result = {"arc_id": row["arc_id"]}
            for name in ("recipient", "donor"):
                example = row[name]
                tokens = torch.tensor([example["input_ids"]], device="cuda", dtype=torch.long)
                logits = model(tokens, use_cache=False).logits[0, -1]
                label_logits = logits[example["label_ids"]].cpu()
                if not torch.isfinite(label_logits).all():
                    raise ValueError(f"Nonfinite label scores for {row['arc_id']} {name}")
                result[name] = {
                    "label_logits": label_logits.tolist(),
                    "vocabulary_top_token": int(logits.argmax()),
                }
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()


def main():
    from transformers import AutoModelForCausalLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Phi-2 snapshot")
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Frozen development.json or assignment.json"
    )
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh results directory")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    if digest(args.inputs) != args.inputs_sha256:
        raise ValueError("Assignment digest mismatch.")
    assignment = json.loads(args.inputs.read_bytes())
    if (
        assignment["model_revision"] != MODEL_REVISION
        or digest(args.model / "tokenizer.json") != TOKENIZER_SHA256
    ):
        raise ValueError("Phi-2 revision or tokenizer mismatch.")
    development = "rows" in assignment
    if development:
        assert len(assignment["rows"]) == 96 and assignment["minimum_correct_pairs"] == 60
    else:
        validate_assignment(assignment)
        settings = assignment["settings"]
        assert (
            DEADLINE,
            SEARCH_DEADLINE,
            CAP,
            DENSITY,
            PROFILES,
            SHORTLIST,
            RESTORATION_ALLOWANCE,
            TOLERANCE,
            CHUNK,
        ) == (
            settings["resident_request_deadline_seconds"],
            settings["candidate_search_deadline_seconds"],
            settings["candidate_cap"],
            settings["retained_fraction"],
            settings["profiles"],
            settings["shortlist"],
            settings["allocator_restoration_bytes"],
            settings["absolute_contrast_tolerance"],
            settings["chunk_size"],
        )
        from nnsight import NNsight

        assert version("nnsight") == "0.5.15"

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 3090"
    assert torch.__version__ == "2.6.0+cu124" and torch.version.cuda == "12.4"
    assert version("transformers") == "4.46.3"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(
        args.output / "runtime.json",
        {
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "nnsight": None if development else version("nnsight"),
            "inputs_sha256": args.inputs_sha256,
        },
    )
    completed = 0
    phase = "model_load"
    try:
        start = time.perf_counter()
        native = AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            device_map={"": 0},
        ).eval()
        torch.cuda.synchronize()
        save_json(
            args.output / "model_load.json",
            {"seconds": time.perf_counter() - start, "fp32": True, "tf32": False},
        )
        if development:
            phase = "development"
            run_development(native, assignment, args.output / "results.jsonl")
            save_json(
                args.output / "terminal.json", {"state": "complete", "pairs": len(assignment["rows"])}
            )
            return
        pilot = args.output / "pilot"
        pilot.mkdir()
        model, tracer = ParallelPhi(native), NNsight(native.model)
        phase = "training_pilot"
        with torch.no_grad():
            for group in assignment["pilots"]:
                if not run_pair(model, tracer, group, args.output, pilot, phase):
                    save_json(
                        args.output / "terminal.json",
                        {"state": "pilot_failed", "group": group["group"], "groups": 0},
                    )
                    return
            save_json(
                args.output / "choices.json",
                {
                    "deadline": DEADLINE,
                    "search_deadline": SEARCH_DEADLINE,
                    "density": DENSITY,
                    "cap": CAP,
                    "profiles": PROFILES,
                    "inputs_sha256": args.inputs_sha256,
                },
            )
            phase = "confirmation"
            for group in assignment["groups"]:
                run_pair(model, tracer, group, args.output, args.output, phase)
                completed += 1
    except Exception as exc:
        save_json(
            args.output / "terminal.json",
            {
                "state": "failed",
                "phase": phase,
                "groups": completed,
                "reason": f"{type(exc).__name__}: {exc}",
            },
        )
        raise
    save_json(args.output / "terminal.json", {"state": "complete", "groups": completed})


if __name__ == "__main__":
    main()
