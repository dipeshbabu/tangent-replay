"""One-forward-per-input native cloze competence measurement.

One fixed format and the complete DEV8/TEST32 manifest are bound before model
loading. Completed native forward records are reused with full-key equality.
This measures task competence, not causal mechanism discovery or compiler speed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
INPUT_HOME = ROOT / "artifacts/pythia_compiler_study_v1/color_cloze_proposal_v1"
DEFAULT_OUTPUT = ROOT / "outputs/pythia_color_cloze_feasibility_v1"
MODELS = ("70m", "160m", "410m")
OBSERVER = ROOT / "src/routing_aware_atos/pythia_native_cloze_observer_v1.py"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prompt_plan(manifest, key):
    """Deduplicate physical inputs before execution; retain every cohort record."""
    unique = {}
    texts = {}
    for stage in ("DEV", "TEST"):
        for index, record in enumerate(manifest["records"][stage]):
            for role, text_field, token_field in (("recipient", "text", "input_ids"),
                                                   ("donor", "donor_text", "donor_input_ids")):
                ids = tuple(map(int, record[token_field]))
                entry = unique.setdefault(ids, {"input_ids": list(ids), "texts": [], "occurrences": [], "capture_anchors": False})
                entry["occurrences"].append({"stage": stage, "record": index, "role": role})
                entry["capture_anchors"] |= key == "410m" and stage == "TEST"
                if record[text_field] not in entry["texts"]:
                    entry["texts"].append(record[text_field])
                texts.setdefault(record[text_field], []).append({"stage": stage, "record": index, "role": role})
    return list(unique.values()), {
        "cohort_pairs": {stage: len(manifest["records"][stage]) for stage in ("DEV", "TEST")},
        "physical_requests": sum(len(entry["occurrences"]) for entry in unique.values()),
        "unique_input_id_sequences": len(unique), "unique_rendered_texts": len(texts),
        "duplicate_input_groups": [entry["occurrences"] for entry in unique.values() if len(entry["occurrences"]) > 1],
        "duplicate_text_groups": [group for group in texts.values() if len(group) > 1],
        "units": "Source-record clusters with paired recipient/donor observations; repeated physical inputs are never counted as extra native forwards",
    }


def native_sources():
    found = {}
    for package in ("torch", "transformers"):
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            raise RuntimeError("Missing pinned native package: " + package)
        found[package] = {"version": importlib.metadata.version(package)}
        if package == "transformers":
            path = Path(spec.origin).parent / "models/gpt_neox/modeling_gpt_neox.py"
            found[package].update(path=str(path), sha256=digest(path))
    return found


def freeze(output, key):
    manifest_path, protocol_path = INPUT_HOME / "inputs.json", INPUT_HOME / "protocol.json"
    manifest, proposal = read(manifest_path), read(protocol_path)
    if manifest["protocol"] != proposal or proposal["format_name"] != "plain_cloze_zero_shot_v1" or proposal["exemplars"]:
        raise ValueError("The single fixed cloze format or its proposal frame changed.")
    if set(manifest["records"]) != {"DEV", "TEST"} or [len(manifest["records"][stage]) for stage in ("DEV", "TEST")] != [8, 32]:
        raise ValueError("The complete DEV8/TEST32 cohorts must be retained.")
    _, inventory = prompt_plan(manifest, key)
    paths = (Path(__file__), OBSERVER, ROOT / "analyses/prepare_pythia_color_cloze_proposal_v1.py",
             ROOT / "tests/test_pythia_color_cloze_feasibility_source_v1.py",
             ROOT / "experiments/pythia_compiler_study/model.py",
             ROOT / "experiments/pythia_compiler_study/cuda_reference.py",
             manifest_path, protocol_path, ROOT / "configs/finite_change/pythia_scaling_v1.json",
             ROOT / "artifacts/pythia_compiler_study_v1" / (key + "_checkpoint_cache_v1.json"))
    value = {
        "schema": "pythia_native_color_cloze_feasibility_protocol_v1", "model": key,
        "declared_variants": list(MODELS), "sources_and_inputs": {str(path.relative_to(ROOT)): digest(path) for path in paths},
        "native_sources": native_sources(), "input_inventory": inventory,
        "format": proposal["format"], "format_name": proposal["format_name"], "exemplars": [],
        "stages_kept_separate": ["DEV", "TEST"], "selection_or_filtering_by_model_outcomes": False,
        "native_queries": "At most one original full forward per unique exact input-ID sequence and bound native profile; terminal records reused",
        "observer_policy": {"410m_TEST": "Capture R0..RL,A/M/H0..L-1,N,Y during the same native forward",
                            "other": "Save final full-vocabulary logits only",
                            "math": "Read-only clone observers; no intervention or floating-point replacement"},
        "precision": "FP32", "tf32": False, "attention": "eager", "autocast": False,
        "cpu_threads_before_model_loading": {"intraop": 1, "interop": 1},
        "metrics": {"primary": "Unrestricted next-token accuracy, recipient/donor separately and both-correct pair rate",
                    "secondary": "Strict target-color versus fixed alternative-color preference; ties separate"},
        "failure_policy": "Keep failed terminal attempts; missing observations suppress complete-cohort accuracy rather than being omitted",
        "scope": "Task-competence feasibility only; no mechanism, compiler performance or prompt-format selection claim",
        "existing_study_registration_changed": False,
    }
    value = json.loads(json.dumps(value))
    path = Path(output) / "protocol_receipt.json"
    if path.exists():
        old = read(path)
        old.pop("created_utc", None)
        if old != value:
            raise ValueError("Preserve the existing cloze trial and use a new trial for changed sources.")
    else:
        save(path, {**value, "created_utc": datetime.now(timezone.utc).isoformat()})
    return path, manifest


def forward_key(environment, ids, capture_anchors):
    fields = ("repository", "revision", "checkpoint_sha256", "native_implementation_sha256", "torch", "transformers",
              "gpu", "gpu_total_bytes", "cuda_runtime", "device_capability", "driver_device_frame")
    return canonical({"schema": "pythia_original_native_cloze_forward_v1",
                      "native_profile": {field: environment.get(field) for field in fields},
                      "observer_source_sha256": digest(OBSERVER), "capture_anchors": bool(capture_anchors),
                      "input_ids": list(map(int, ids)), "candidate_batch": 1,
                      "precision": "FP32", "tf32": False, "attention": "eager", "use_cache": False,
                      "full_native_projection": True})


def validate_arrays(key, arrays):
    observation = json.loads(str(arrays["observation_json"].item()))
    identity = json.loads(key)
    expected = np.asarray(identity["input_ids"], dtype=np.int64)
    if str(arrays["canonical_forward_key"].item()) != key or not np.array_equal(arrays["input_ids"], expected):
        raise ValueError("The saved forward arrays have another complete native/input key.")
    scores = arrays["full_logits"]
    geometry = observation["native_geometry"]
    if (scores.dtype != np.float32 or scores.shape != (geometry["vocabulary_rows"],)
            or observation["native_full_forwards"] != 1 or observation["state_restored"] is not True):
        raise ValueError("The terminal native output is not a complete original FP32 vocabulary vector.")
    if identity["capture_anchors"]:
        layers = geometry["layers"]
        required = {"R" + str(index) for index in range(layers + 1)}
        required |= {kind + str(index) for kind in ("A", "M", "H") for index in range(layers)}
        required.add("N")
        expected_shape = (1, len(expected), geometry["hidden_width"])
        if any(name not in arrays or arrays[name].dtype != np.float32 or arrays[name].shape != expected_shape for name in required):
            raise ValueError("A terminal record omits the predeclared native factual anchor trace.")
        if "Y" not in arrays or not np.array_equal(arrays["Y"].view(np.uint32), scores.view(np.uint32)):
            raise ValueError("The saved factual Y anchor differs from the same native final logits.")
    return observation


def _terminal_from_arrays(path, key, raw, arrays, recovered=False):
    observation = validate_arrays(key, arrays)
    report = {"schema": "pythia_original_native_cloze_forward_record_v1", "canonical_forward_key": key,
              "completed": True, "arrays": raw.name, "arrays_sha256": digest(raw),
              "observation": observation, "recovered_without_model_query": recovered}
    save(path, report)
    return report


def load_terminal(path, key):
    """Validate an existing complete record, or recover its committed raw array."""
    path = Path(path)
    raw = path.with_suffix(".npz")
    if path.exists():
        record = read(path)
        if record["canonical_forward_key"] != key:
            raise ValueError("A terminal digest collision or changed native profile was detected.")
        if not record["completed"]:
            return record, None
        raw = (path.parent / record["arrays"]).resolve()
        if raw != path.with_suffix(".npz").resolve():
            raise ValueError("A terminal forward changed its raw-cache location.")
        if digest(raw) != record["arrays_sha256"]:
            raise ValueError("A completed native forward array changed.")
    elif not raw.exists():
        return None, None
    with np.load(raw, allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    validate_arrays(key, arrays)
    if not path.exists():
        record = _terminal_from_arrays(path, key, raw, arrays, recovered=True)
    return record, arrays


def ensure_forward(model, environment, entry, cache, observe=None):
    key = forward_key(environment, entry["input_ids"], entry["capture_anchors"])
    path = Path(cache) / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    old, arrays = load_terminal(path, key)
    if old is not None:
        return path, old, arrays, False
    if observe is None:
        from routing_aware_atos.pythia_native_cloze_observer_v1 import observe
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        arrays, observation = observe(model, entry["input_ids"], capture_anchors=entry["capture_anchors"])
    except Exception as error:
        report = {"schema": "pythia_original_native_cloze_forward_record_v1", "canonical_forward_key": key,
                  "completed": False, "arrays": None, "native_forward_attempts": 1,
                  "error": {"type": type(error).__name__, "message": str(error)}}
        save(path, report)
        return path, report, None, True
    arrays = dict(arrays, canonical_forward_key=np.asarray(key), observation_json=np.asarray(canonical(observation)))
    raw = path.with_suffix(".npz")
    temporary = raw.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(raw)
    report = _terminal_from_arrays(path, key, raw, arrays)
    return path, report, arrays, True


def prediction(scores, target, alternative):
    if scores is None or not np.isfinite(scores).all():
        return {"available": False}
    margin = float(scores[target] - scores[alternative])
    answer = int(scores.argmax())
    return {"available": True, "argmax": answer, "unrestricted_correct": answer == target,
            "forced_strict_correct": margin > 0, "forced_tie": margin == 0,
            "target_label": target, "alternative_label": alternative, "target_minus_alternative": margin}


def stage_summary(rows):
    summary = {"planned_pairs": len(rows), "complete_pairs": sum(row["recipient"]["available"] and row["donor"]["available"] for row in rows)}
    for role in ("recipient", "donor"):
        values = [row[role] for row in rows]
        observed = [value for value in values if value["available"]]
        complete = len(observed) == len(values)
        summary[role] = {"planned_prompts": len(values), "available_prompts": len(observed),
                         "unrestricted_correct": sum(value["unrestricted_correct"] for value in observed),
                         "forced_strict_correct": sum(value["forced_strict_correct"] for value in observed),
                         "forced_ties": sum(value["forced_tie"] for value in observed),
                         "unrestricted_accuracy": sum(value["unrestricted_correct"] for value in observed) / len(values) if complete else None,
                         "forced_strict_accuracy": sum(value["forced_strict_correct"] for value in observed) / len(values) if complete else None}
    both = sum(row["recipient"].get("unrestricted_correct", False) and row["donor"].get("unrestricted_correct", False) for row in rows)
    summary["both_correct_pairs"] = both
    summary["both_correct_pair_rate"] = both / len(rows) if summary["complete_pairs"] == len(rows) else None
    return summary


def run(model, tokenizer, environment, output, key, manifest):
    receipt, verified = freeze(output, key)
    if verified != manifest:
        raise ValueError("The frozen cloze inputs changed during loading.")
    plan, inventory = prompt_plan(manifest, key)
    for entry in plan:
        for text in entry["texts"]:
            if tokenizer.encode(text, add_special_tokens=False) != entry["input_ids"]:
                raise ValueError("The original native tokenizer differs from the frozen cloze IDs.")
    outputs, cache_links = {}, []
    new_attempts = 0
    cache = DEFAULT_OUTPUT / "native_cache" / key
    for entry in plan:
        path, report, arrays, executed = ensure_forward(model, environment, entry, cache)
        # Full native anchor traces are committed to the terminal cache. Keep
        # only final vectors while assembling competence summaries on the host.
        final = {"full_logits": arrays["full_logits"]} if arrays is not None else None
        outputs[tuple(entry["input_ids"])] = (path, report, final)
        new_attempts += int(executed)
        cache_links.append({"record": str(path.relative_to(ROOT)), "record_sha256": digest(path),
                            "completed": report["completed"], "capture_anchors": entry["capture_anchors"]})
    stages = {}
    for stage in ("DEV", "TEST"):
        rows = []
        for index, item in enumerate(manifest["records"][stage]):
            recipient = outputs[tuple(item["input_ids"])][2]
            donor = outputs[tuple(item["donor_input_ids"])][2]
            first, second = item["labels"]
            rows.append({"record": index, "identity": item["identity"], "cluster": item["cluster"],
                         "recipient": prediction(recipient["full_logits"] if recipient is not None else None, first, second),
                         "donor": prediction(donor["full_logits"] if donor is not None else None, second, first)})
        stages[stage] = {"summary": stage_summary(rows), "rows": rows}
    summary = {"schema": "pythia_native_color_cloze_feasibility_result_v1", "model": key,
               "protocol_receipt_sha256": digest(receipt), "input_manifest_sha256": digest(INPUT_HOME / "inputs.json"),
               "input_inventory": inventory, "stages": stages, "native_cache": cache_links,
               "new_native_forward_attempts_this_run": new_attempts,
               "complete": all(value["summary"]["complete_pairs"] == len(value["rows"]) for value in stages.values()),
               "selection_or_filtering_by_outcomes": False,
               "scope": "One fixed task-competence measurement; no causal-mechanism or compiler-performance result"}
    path = Path(output) / "results.json"
    if path.exists():
        old = read(path)
        left, right = dict(old), dict(summary)
        left.pop("new_native_forward_attempts_this_run", None)
        right.pop("new_native_forward_attempts_this_run", None)
        if left != right:
            raise ValueError("A completed feasibility summary changed despite immutable terminal forward records.")
        return {**old, "new_native_forward_attempts_this_run": new_attempts, "completed_summary_reused": True}
    save(path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--trial", default="trial_v1")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = (args.output_root / args.model / args.trial).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Keep the native feasibility trial inside the workspace.")
    receipt, manifest = freeze(output, args.model)
    import subprocess
    import torch
    from experiments.pythia_compiler_study.model import load_model

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    model, tokenizer, environment = load_model(args.model)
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
        old = read(path)
        if forward_key(old, (1,), False) != forward_key(environment, (1,), False):
            raise ValueError("The resumed native device/checkpoint profile changed.")
    else:
        save(path, environment)
    try:
        result = run(model, tokenizer, environment, output, args.model, manifest)
    except Exception as error:
        import traceback

        failure = output / "failures" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
        save(failure, {"protocol_receipt_sha256": digest(receipt), "type": type(error).__name__,
                        "message": str(error), "traceback": traceback.format_exc(), "terminal_forward_records_preserved": True})
        raise
    print(json.dumps({"model": args.model, "complete": result["complete"],
                      "new_native_forward_attempts_this_run": result["new_native_forward_attempts_this_run"],
                      "stages": {stage: data["summary"] for stage, data in result["stages"].items()}}, indent=2))


if __name__ == "__main__":
    main()
