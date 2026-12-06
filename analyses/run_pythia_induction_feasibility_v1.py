"""DEV-only original-native repeated-token competence gate; no TEST executor."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

from analyses import prepare_pythia_induction_proposal_v1 as proposal
from analyses import run_pythia_color_cloze_feasibility_v1 as native


ROOT = proposal.ROOT
OUTPUT = ROOT / "outputs/pythia_induction_feasibility_v1"


def gate(rows):
    if len(rows) != 8 or [row["index"] for row in rows] != list(range(8)) or len({row["identity"] for row in rows}) != 8:
        raise ValueError("The fixed DEV gate requires all eight distinct pairs in original order.")
    complete = sum(row["recipient"].get("available", False) and row["donor"].get("available", False) for row in rows)
    both = sum(row["recipient"].get("unrestricted_correct", False) and row["donor"].get("unrestricted_correct", False) for row in rows)
    state_restored = all(row["native_records_finite_and_state_restored"] for row in rows)
    return {"planned_pairs": 8, "complete_pairs": complete,
            "recipient_top1_correct": sum(row["recipient"].get("unrestricted_correct", False) for row in rows),
            "donor_top1_correct": sum(row["donor"].get("unrestricted_correct", False) for row in rows),
            "both_correct_pairs": both, "both_correct_rate": both / 8 if complete == 8 else None,
            "required_both_correct_pairs": 6, "all_native_records_finite_and_state_restored": state_restored,
            "competence_gate_passed": bool(complete == 8 and both >= 6 and state_restored),
            "TEST_executed": False, "scope": "Fixed DEV competence gate; no mechanistic inference"}


def dev_plan(manifest):
    entries = []
    for index, row in enumerate(manifest["records"]["DEV"]):
        for role, field in (("recipient", "input_ids"), ("donor", "donor_input_ids")):
            entries.append({"index": index, "identity": row["identity"], "role": role,
                            "input_ids": row[field], "capture_anchors": False})
    if len(entries) != 16 or len({tuple(entry["input_ids"]) for entry in entries}) != 16:
        raise ValueError("Every fixed DEV recipient/donor must have one distinct native request.")
    return entries


def freeze(output, key):
    manifest, inventory = proposal.prepare()
    output = Path(output).resolve()
    if not output.is_relative_to(OUTPUT.resolve()):
        raise ValueError("Keep this separate feasibility branch in its own output tree.")
    paths = (Path(__file__), ROOT / "analyses/prepare_pythia_induction_proposal_v1.py",
             ROOT / "tests/test_pythia_induction_feasibility_cpu_v1.py",
             ROOT / "analyses/run_pythia_color_cloze_feasibility_v1.py", native.OBSERVER,
             ROOT / "experiments/pythia_compiler_study/model.py", ROOT / "experiments/pythia_compiler_study/cuda_reference.py",
             proposal.HOME / "inputs.json", proposal.HOME / "pool.json", proposal.HOME / "protocol.json",
             ROOT / "artifacts/pythia_compiler_study_v1" / (key + "_checkpoint_cache_v1.json"))
    value = {"schema": "pythia_induction_dev_native_protocol_v1", "model": key,
             "sources_and_inputs": {str(path.relative_to(ROOT)): proposal.digest(path) for path in paths},
             "native_sources": native.native_sources(), "inventory": inventory,
             "execution_stage": "DEV", "native_request_plan": dev_plan(manifest),
             "competence_gate": manifest["protocol"]["competence_gate"],
             "precision": "FP32", "tf32": False, "attention": "original_eager", "candidate_batch": 1,
             "full_sequence_native_head": True, "native_requests_planned": 16,
             "TEST_execution": False, "TEST_output_reading": False,
             "cache_policy": "Reuse only exact original-native full-forward identity/input matches; preserve failed terminal attempts without retry",
             "outcome_filtering": False, "new_intervention_backend": False,
             "primary_registration_modified": False}
    path = output / "protocol_receipt.json"
    if path.exists():
        previous = proposal.read(path)
        previous.pop("created_utc", None)
        if previous != value:
            raise ValueError("Preserve a prior DEV trial rather than changing its source/input allocation.")
    else:
        native.save(path, {**value, "created_utc": datetime.now(timezone.utc).isoformat()})
    return path, manifest


def run(model, environment, output, key, manifest, observe=None):
    receipt, verified = freeze(output, key)
    if verified != manifest:
        raise ValueError("The prospective task changed during loading.")
    outputs, links, attempts = {}, [], 0
    cache = OUTPUT / "native_cache" / key
    for entry in dev_plan(manifest):
        path, report, arrays, executed = native.ensure_forward(model, environment, entry, cache, observe=observe)
        attempts += int(executed)
        outputs[(entry["index"], entry["role"])] = (report, arrays)
        links.append({"index": entry["index"], "role": entry["role"], "record": str(path.relative_to(ROOT)),
                      "record_sha256": proposal.digest(path), "completed": report["completed"]})
    rows = []
    for index, item in enumerate(manifest["records"]["DEV"]):
        predictions, healthy = {}, True
        for role, target, alternative in (("recipient", item["labels"][0], item["labels"][1]),
                                           ("donor", item["labels"][1], item["labels"][0])):
            report, arrays = outputs[(index, role)]
            scores = arrays["full_logits"] if arrays is not None else None
            predictions[role] = native.prediction(scores, target, alternative)
            observation = report.get("observation", {})
            healthy &= bool(report["completed"] and observation.get("state_restored")
                            and observation.get("finite_logits") and predictions[role]["available"])
        rows.append({"index": index, "identity": item["identity"], **predictions,
                     "native_records_finite_and_state_restored": bool(healthy)})
    result = {"schema": "pythia_induction_dev_native_result_v1", "model": key,
              "protocol_receipt_sha256": proposal.digest(receipt), "rows": rows, "gate": gate(rows),
              "native_forward_records": links, "full_native_forwards_in_complete_plan": 16,
              "TEST_model_queries": 0, "TEST_model_outputs_read": 0,
              "new_native_forward_attempts_this_run": attempts,
              "prior_task_failures_preserved": True, "scope": "Native task competence only; no head discovery, causal intervention or speed result"}
    path = Path(output) / "summary.json"
    if path.exists():
        old = proposal.read(path)
        for value in (result, old):
            value.pop("new_native_forward_attempts_this_run", None)
        if old != result:
            raise ValueError("A terminal DEV summary disagrees with the unchanged native records.")
        return {**old, "new_native_forward_attempts_this_run": attempts, "completed_summary_reused": True}
    native.save(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=proposal.MODELS, required=True)
    parser.add_argument("--trial", default="trial_v1")
    parser.add_argument("--execute", action="store_true", help="Root-owned GPU worker only; DEV16 forwards, never TEST")
    args = parser.parse_args()
    output = OUTPUT / args.model / args.trial
    receipt, manifest = freeze(output, args.model)
    if not args.execute:
        print(json.dumps({"frozen": True, "model": args.model, "protocol_sha256": proposal.digest(receipt), "GPU_or_model_calls": 0, "TEST_executed": False}))
        return
    import subprocess
    import torch
    from experiments.pythia_compiler_study.model import load_model

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    model, tokenizer, environment = load_model(args.model)
    expected_tokenizer = manifest["protocol"]["models"][args.model]["tokenizer_sha256"]
    if (environment["key"] != args.model or len(tokenizer) <= max(proposal.read(proposal.HOME / "pool.json")["ids"])
            or tokenizer.bos_token_id != proposal.BOS_ID or tokenizer.eos_token_id != proposal.BOS_ID):
        raise ValueError("The loaded native tokenizer/model does not cover the fixed pool.")
    tokenizer_receipt = next(item for item in environment["verified_cache_files"] if item["file"] == "tokenizer.json")
    if tokenizer_receipt["sha256"] != expected_tokenizer:
        raise ValueError("The loaded tokenizer differs from the frozen common pool.")
    environment.update(cuda_runtime=torch.version.cuda, device_capability=list(torch.cuda.get_device_capability()),
                       torch_intraop_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
    try:
        environment["driver_device_frame"] = subprocess.check_output(
            ["rtk", "proxy", "nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader"],
            text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as error:
        environment["driver_device_frame"] = {"unavailable": type(error).__name__}
    path = output / "environment.json"
    if path.exists():
        if native.forward_key(proposal.read(path), (1,), False) != native.forward_key(environment, (1,), False):
            raise ValueError("The native checkpoint/device/environment changed during resume.")
    else:
        native.save(path, environment)
    try:
        result = run(model, environment, output, args.model, manifest)
    except Exception as error:
        import traceback
        failure = output / "failures" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
        native.save(failure, {"protocol_receipt_sha256": proposal.digest(receipt), "type": type(error).__name__,
                              "message": str(error), "traceback": traceback.format_exc(), "terminal_records_preserved": True,
                              "TEST_model_queries": 0})
        raise
    print(json.dumps({"model": args.model, "gate": result["gate"],
                      "new_native_forward_attempts_this_run": result["new_native_forward_attempts_this_run"]}, indent=2))


if __name__ == "__main__":
    main()
