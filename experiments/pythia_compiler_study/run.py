"""Execute and resume the frozen local Pythia intervention experiments."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from routing_aware_atos import pythia_compiler_v1 as compiler
from .execution import (HOME, OUT, ROOT, RESTORATION_ALLOWANCE, digest, errors, freeze,
                        literal_bank, measured_cell, read, save, save_arrays, state_identity, evaluate, MODES,
                        prepare_context, close_context)
from .inputs import BANK_SIZES, FRACTIONS, MODEL_GEOMETRY, make_bank, seed_for, sharing_opportunity
from .ranking import rank_nodes


def bank(key, task, group, fraction, scores, count=1024):
    geometry = MODEL_GEOMETRY[key]
    nodes = geometry["layers"] * (geometry["heads"] + 1)
    return make_bank(nodes, fraction, count, seed_for(key, task, group, fraction), scores)


def qualification(model, key, inputs):
    from .reference import native_reference
    folder = OUT / key / "qualification"
    summaries = []
    geometry = MODEL_GEOMETRY[key]
    nodes = geometry["layers"] * (geometry["heads"] + 1)
    for task in ("ioi", "colors"):
        for group in inputs["tasks"][task]["development"]:
            target = folder / (task + "_" + str(group["group"]) + ".json")
            if target.exists():
                summaries.append(read(target))
                continue
            record = group["discovery"][0]
            rng = np.random.default_rng(seed_for("qualification", key, task, group["group"]))
            masks = [np.ones(nodes, bool), np.zeros(nodes, bool)]
            for fraction in FRACTIONS:
                for _ in range(3):
                    mask = np.zeros(nodes, bool)
                    mask[rng.choice(nodes, max(1, round(nodes * fraction)), replace=False)] = True
                    masks.append(mask)
            masks = np.asarray(masks)
            before = state_identity(model)
            baseline_memory = torch.cuda.memory_allocated()
            archived = (OUT / key / "development_trials/changed_readout_shape_v1/qualification" /
                        (task + "_" + str(group["group"]) + ".npz"))
            reference_reuse = None
            if archived.exists():
                with np.load(archived, allow_pickle=False) as saved:
                    if not np.array_equal(saved["masks"], masks):
                        raise ValueError("Archived canonical qualification masks differ.")
                    reference = {"logits": torch.from_numpy(saved["reference_logits"].copy()),
                                 "contrasts": saved["reference_contrasts"].tolist()}
                reference_reuse = {"path": str(archived.relative_to(ROOT)), "sha256": digest(archived)}
            else:
                reference = native_reference(model, record, masks, return_logits=True)
            context = compiler.prepare(model, record["input_ids"], record["donor_input_ids"], record["labels"])
            arrays = {"masks": masks, "reference_logits": reference["logits"].numpy(),
                      "reference_contrasts": reference["contrasts"]}
            comparisons = []
            for mode in MODES:
                batches = (1,) if mode.startswith("canonical_") else (1, 4)
                for batch in batches:
                    value = evaluate(context, masks, mode=mode, batch=batch, return_logits=True)
                    comparison = errors(value["contrasts"], reference["contrasts"])
                    full = value["logits"].numpy()
                    expected = reference["logits"].numpy()
                    delta = full - expected
                    scaled_inf = float(np.max(np.abs(delta))) / max(1.0, float(np.max(np.abs(expected))))
                    scaled_l2 = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(expected)))
                    argmax_equal = bool(np.array_equal(full.argmax(1), expected.argmax(1)))
                    comparison.update(mode=mode, batch=batch, full_scaled_infinity=scaled_inf,
                                      full_scaled_l2=scaled_l2, argmax_equal=argmax_equal)
                    comparison["passed"] = comparison["passed"] and scaled_inf <= 1e-4 and scaled_l2 <= 1e-4 and argmax_equal
                    comparisons.append(comparison)
                    arrays[mode + "_b" + str(batch) + "_logits"] = full
                    arrays[mode + "_b" + str(batch) + "_contrasts"] = value["contrasts"]
            del context, value, full, expected, delta
            gc.collect()
            torch.cuda.synchronize()
            arrays_path = target.with_suffix(".npz")
            save_arrays(arrays_path, **arrays)
            result = {"model": key, "task": task, "group": group["group"], "comparisons": comparisons,
                      "reused_canonical_reference": reference_reuse,
                      "state_restored": state_identity(model) == before,
                      "temporary_restoration_passed": torch.cuda.memory_allocated() <= baseline_memory + RESTORATION_ALLOWANCE,
                      "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path)}
            result["passed"] = all(row["passed"] for row in comparisons) and result["state_restored"] and result["temporary_restoration_passed"]
            save(target, result)
            summaries.append(result)
            print("qualification", key, task, group["group"], result["passed"], flush=True)
    save(folder / "summary.json", {"model": key, "passed": all(row["passed"] for row in summaries), "cases": summaries})
    return summaries


def development(model, key, inputs):
    folder = OUT / key / "development"
    if (folder / "choice.json").exists():
        return read(folder / "choice.json")
    qualification_rows = qualification(model, key, inputs)
    qualified_configs = {(mode, batch) for mode in MODES for batch in (1, 4)
                         if all(any(item["passed"] for item in row["comparisons"]
                                    if item["mode"] == mode and item["batch"] == batch)
                                for row in qualification_rows)}
    group = inputs["tasks"]["ioi"]["development"][0]
    record = group["discovery"][0]
    nodes = MODEL_GEOMETRY[key]["layers"] * (MODEL_GEOMETRY[key]["heads"] + 1)
    masks = make_bank(nodes, .10, 256, seed_for("development", key))
    reference, _ = literal_bank(model, record, masks, folder / "canonical")
    rows = []
    for mode in MODES:
        batches = (1,) if mode == "serial" or mode.startswith("canonical_") else (1, 2, 4, 8, 16)
        for batch in batches:
            path = folder / (mode + "_b" + str(batch) + ".json")
            value = measured_cell(model, record, masks, mode, batch, reference, path,
                                  {"model": key, "stage": "development", "fraction": .10, "candidates": 256})
            raw_passed = (value.get("completed", False) and value["comparison"]["passed"]
                          and value["temporary_restoration_passed"] and value["state_restored"])
            if raw_passed and (mode, batch) not in qualified_configs and batch not in (1, 4):
                if qualify_additional_batch(model, key, mode, batch, inputs):
                    qualified_configs.add((mode, batch))
            value["pretrained_configuration_qualification_passed"] = (mode, batch) in qualified_configs
            value["qualified"] = (value.get("completed", False) and value["comparison"]["passed"]
                                  and value["temporary_restoration_passed"] and value["state_restored"]
                                  and (mode, batch) in qualified_configs)
            save(path, value)
            rows.append(value)
            print("development", key, mode, batch, value.get("seconds"), value["qualified"], flush=True)
    choices = {}
    for mode in MODES:
        valid = [row for row in rows if row["mode"] == mode and row["qualified"]]
        if valid:
            best = min(valid, key=lambda row: row["seconds"])
            choices[mode] = {"mode": mode, "batch": best["candidate_batch"], "development_seconds": best["seconds"]}
    native = [choices[mode] for mode in ("dense", "prefix", "skip", "grouped", "serial", "canonical_cached") if mode in choices]
    existing = [choices[mode] for mode in ("compiled", "cached_compiled", "canonical_cached") if mode in choices]
    shared = [choices[mode] for mode in ("shared", "canonical_shared") if mode in choices]
    if not native or not existing or not shared:
        raise ArithmeticError("Development has no qualified native/compiled configuration. Preserve the failed allocation.")
    result = {"model": key, "native": min(native, key=lambda row: row["development_seconds"]),
              "compiled": min(existing, key=lambda row: row["development_seconds"]),
              "shared": min(shared, key=lambda row: row["development_seconds"]), "all_modes": choices,
              "selection_uses_development_only": True, "positive_speedup_admission_required": False}
    save(folder / "choice.json", result)
    return result


def qualify_additional_batch(model, key, mode, batch, inputs):
    folder = OUT / key / "qualification"
    target = folder / ("extra_" + mode + "_b" + str(batch) + ".json")
    if target.exists():
        return read(target)["passed"]
    results = []
    arrays = {}
    for task in ("ioi", "colors"):
        for group in inputs["tasks"][task]["development"]:
            name = task + "_" + str(group["group"])
            with np.load(folder / (name + ".npz"), allow_pickle=False) as recorded:
                masks = recorded["masks"].copy()
                reference_logits = recorded["reference_logits"].copy()
                reference_contrasts = recorded["reference_contrasts"].copy()
            record = group["discovery"][0]
            context = compiler.prepare(model, record["input_ids"], record["donor_input_ids"], record["labels"])
            value = evaluate(context, masks, mode=mode, batch=batch, return_logits=True)
            actual = value["logits"].numpy()
            comparison = errors(value["contrasts"], reference_contrasts)
            comparison["argmax_equal"] = bool(np.array_equal(actual.argmax(1), reference_logits.argmax(1)))
            delta = actual - reference_logits
            comparison["full_scaled_infinity"] = float(np.max(np.abs(delta))) / max(1.0, float(np.max(np.abs(reference_logits))))
            comparison["full_scaled_l2"] = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(reference_logits)))
            comparison["passed"] = comparison["passed"] and comparison["argmax_equal"] and comparison["full_scaled_infinity"] <= 1e-4 and comparison["full_scaled_l2"] <= 1e-4
            comparison.update(task=task, group=group["group"])
            results.append(comparison)
            arrays[name + "_actual_logits"] = actual
            arrays[name + "_reference_logits"] = reference_logits
            arrays[name + "_contrasts"] = value["contrasts"]
            arrays[name + "_reference_contrasts"] = reference_contrasts
            del context, value
    arrays_path = target.with_suffix(".npz")
    save_arrays(arrays_path, **arrays)
    result = {"mode": mode, "batch": batch, "cases": results,
              "passed": all(row["passed"] for row in results),
              "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path)}
    save(target, result)
    return result["passed"]


def group_banks(model, key, task, group, folder):
    scores_path = folder / "ranking.json"
    if scores_path.exists():
        scores = np.asarray(read(scores_path)["scores"])
    else:
        started = time.perf_counter()
        scores = rank_nodes(model, group["discovery"], steps=5)
        torch.cuda.synchronize()
        save(scores_path, {"scores": scores.tolist(), "seconds": time.perf_counter() - started,
                           "method": "Five-step native node-gradient proposals", "discovery_only": True})
    banks = {}
    for fraction in FRACTIONS:
        path = folder / ("bank_" + str(fraction) + ".npz")
        expected = bank(key, task, group["group"], fraction, scores)
        if path.exists():
            with np.load(path, allow_pickle=False) as arrays:
                if not np.array_equal(arrays["masks"], expected):
                    raise ValueError("A saved proposal bank changed.")
        else:
            save_arrays(path, masks=expected, scores=scores)
        banks[fraction] = expected
    return banks


def validate_selected(model, group, selected_mask, config=None):
    from .reference import native_reference
    selected, full, contrasts, targets, correctness, method_logits, comparisons = [], [], [], [], [], [], []
    for record in group["heldout"]:
        value = native_reference(model, record, [selected_mask], return_logits=True)
        logits = value["logits"][0].numpy()
        original = value["full_logits"].numpy()
        a, b = record["labels"]
        selected.append(logits)
        full.append(original)
        contrasts.append(float(logits[a] - logits[b]))
        targets.append(float(original[a] - original[b]))
        correctness.append({"selected": int(logits.argmax()) == a, "full": int(original.argmax()) == a,
                            "selected_argmax": int(logits.argmax()), "full_argmax": int(original.argmax()), "target": a})
        if config is not None:
            context = prepare_context(model, record, config["mode"])
            try:
                actual = evaluate(context, [selected_mask], mode=config["mode"],
                                  batch=config["batch"], return_logits=True)
            finally:
                close_context(context)
            method = actual["logits"][0].numpy()
            comparison = errors(actual["contrasts"], value["contrasts"])
            comparison["argmax_equal"] = int(method.argmax()) == int(logits.argmax())
            delta = method - logits
            comparison["full_scaled_infinity"] = float(np.max(np.abs(delta))) / max(1.0, float(np.max(np.abs(logits))))
            comparison["full_scaled_l2"] = float(np.linalg.norm(delta)) / max(1.0, float(np.linalg.norm(logits)))
            comparison["passed"] = comparison["passed"] and comparison["argmax_equal"] and comparison["full_scaled_infinity"] <= 1e-4 and comparison["full_scaled_l2"] <= 1e-4
            comparisons.append(comparison)
            method_logits.append(method)
            del context, actual
    return {"selected_logits": np.asarray(selected), "full_logits": np.asarray(full),
            "contrasts": np.asarray(contrasts), "targets": np.asarray(targets), "correctness": correctness,
            "method_logits": np.asarray(method_logits), "method_comparisons": comparisons}


def complete_search(model, key, task, group, config, path, metadata, expected_masks, canonical, candidate_count=1024):
    from .reference import native_reference
    if path.exists():
        result = read(path)
        if digest(ROOT / result["arrays"]) != result["arrays_sha256"]:
            raise ValueError("A completed search's raw observations changed.")
        if any(result.get(name) != value for name, value in metadata.items()):
            raise ValueError("A completed search has different experiment metadata.")
        return result
    torch.cuda.synchronize()
    before_memory = torch.cuda.memory_allocated()
    before_state = state_identity(model)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    scores = rank_nodes(model, group["discovery"], steps=5)
    masks = bank(key, task, group["group"], .10, scores)[:candidate_count]
    adaptive = None
    if config.get("adaptive", False):
        from .adaptive import select_exact
        contexts = []
        try:
            for record in group["discovery"]:
                contexts.append(prepare_context(model, record, config["mode"]))
        except BaseException:
            for context in reversed(contexts):
                close_context(context)
            raise
        targets = np.asarray([float((context.clean_logits[0, record["labels"][0]] -
                                      context.clean_logits[0, record["labels"][1]]).cpu())
                              for context, record in zip(contexts, group["discovery"])])
        def evaluate_prompt(index, subset):
            return evaluate(contexts[index], subset, mode=config["mode"], batch=config["batch"])["contrasts"]
        try:
            adaptive = select_exact(group["discovery"], masks, targets, evaluate_prompt, chunk=64)
        finally:
            for context in reversed(contexts):
                close_context(context)
            context = None
        values = adaptive["discovery_contrasts"]
        objective = adaptive["fully_evaluated_total_losses"] / len(targets)
        selected = adaptive["selected_index"]
        del evaluate_prompt, contexts
    else:
        values, targets = [], []
        for record in group["discovery"]:
            context = prepare_context(model, record, config["mode"])
            try:
                value = evaluate(context, masks, mode=config["mode"], batch=config["batch"])
                values.append(value["contrasts"])
                a, b = record["labels"]
                targets.append(float((context.clean_logits[0, a] - context.clean_logits[0, b]).cpu()))
            finally:
                close_context(context)
            del context
        values, targets = np.asarray(values), np.asarray(targets)
        objective = np.mean((values - targets[:, None])**2, axis=0)
        selected = int(np.argmin(objective))
    audits = []
    for index, record in enumerate(group["discovery"]):
        reference = native_reference(model, record, [masks[selected]])
        audits.append(errors([values[index, selected]], reference["contrasts"]))
    validation = validate_selected(model, group, masks[selected], config=config)
    torch.cuda.synchronize()
    if torch.cuda.memory_allocated() > before_memory + RESTORATION_ALLOWANCE:
        gc.collect()
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    restored = torch.cuda.memory_allocated() <= before_memory + RESTORATION_ALLOWANCE
    arrays_path = path.with_suffix(".npz")
    adaptive_arrays = {}
    if adaptive is not None:
        adaptive_arrays = {"adaptive_" + name: adaptive[name] for name in
                           ("partial_losses", "completed_prompt_counts", "rejected_flags", "rejection_incumbents")}
    save_arrays(arrays_path, masks=masks, scores=scores, discovery_contrasts=values, targets=targets,
                objective=objective, selected_mask=masks[selected], heldout_logits=validation["selected_logits"],
                full_logits=validation["full_logits"], heldout_contrasts=validation["contrasts"],
                heldout_targets=validation["targets"], heldout_method_logits=validation["method_logits"],
                canonical_discovery=canonical, **adaptive_arrays)
    bank_identical = bool(np.array_equal(masks, expected_masks))
    observed = np.isfinite(values)
    compared = (values[observed], canonical[observed]) if adaptive is not None else (values, canonical)
    candidate_comparison = errors(*compared) if bank_identical else {"passed": False, "reason": "Proposal banks differ"}
    canonical_objective = np.mean((canonical - targets[:, None])**2, axis=0)
    selected_matches_canonical = selected == int(np.argmin(canonical_objective))
    adaptive_metadata = None
    if adaptive is not None:
        rejected = adaptive["rejected_flags"]
        certificate = bool(np.all(adaptive["partial_losses"][rejected] > adaptive["rejection_incumbents"][rejected]))
        adaptive_metadata = {"enabled": True, "rejection_certificates_passed": certificate,
                             "candidate_prompt_evaluations": adaptive["total_candidate_prompt_evaluations"],
                             "candidates_decided": adaptive["candidates_decided"],
                             "fully_scored_candidates": int(np.sum(adaptive["completed_prompt_counts"] == len(targets))),
                             "rejected_candidates": int(np.sum(rejected))}
    result = {**metadata, "seconds": elapsed, "mode": config["mode"], "batch": config["batch"],
              "selected_index": selected, "selected_objective": float(objective[selected]),
              "independent_validation": audits, "correctness": validation["correctness"],
              "candidate_comparison": candidate_comparison, "proposal_bank_identical": bank_identical,
              "selected_matches_full_canonical": selected_matches_canonical, "adaptive": adaptive_metadata,
              "heldout_method_comparisons": validation["method_comparisons"],
              "temporary_restoration_passed": restored, "state_restored": state_identity(model) == before_state,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path),
              "boundary": "Ranking, bank generation, both discovery requests, selection, independent native discovery audit, held-out native validation and cleanup"}
    result["qualified"] = (restored and result["state_restored"] and candidate_comparison["passed"] and selected_matches_canonical
                           and (adaptive_metadata is None or adaptive_metadata["rejection_certificates_passed"])
                           and all(row["passed"] for row in audits + validation["method_comparisons"]))
    save(path, result)
    return result


def pipeline_smoke(model, key, inputs):
    from .reference import native_reference
    legacy_folder = OUT / key / "pipeline_smoke"
    choice_path = OUT / key / "development/choice.json"
    choice = read(choice_path)
    extended = any(choice.get(name, {}).get("qualification_receipt")
                   for name in ("native", "compiled", "shared"))
    folder = (OUT / key / "pipeline_smoke_extensions" / digest(choice_path)[:16]) if extended else legacy_folder
    target = folder / "summary.json"
    if target.exists():
        previous = read(target)
        if extended and previous.get("choice_sha256") != digest(choice_path):
            raise ValueError("The saved extension smoke has a different development choice.")
        for row in previous["methods"]:
            if digest(ROOT / row["arrays"]) != row["arrays_sha256"]:
                raise ValueError("A saved pipeline smoke's raw observations changed.")
        return previous
    group = inputs["tasks"]["ioi"]["development"][0]
    scores = rank_nodes(model, group["discovery"], steps=5)
    masks = bank(key, "ioi", group["group"], .10, scores)[:64]
    canonical = np.asarray([literal_bank(model, record, masks, legacy_folder / ("canonical_" + str(index)))[0]
                            for index, record in enumerate(group["discovery"])])
    rows = []
    for method in ("compiled", "shared", "shared_adaptive"):
        config = dict(choice["shared"] if method == "shared_adaptive" else choice[method])
        config["adaptive"] = method == "shared_adaptive"
        row = complete_search(model, key, "ioi", group, config, folder / (method + ".json"),
                              {"model": key, "task": "ioi", "group": group["group"],
                               "purpose": "Exposed development pipeline smoke", "method": method},
                              masks, canonical, candidate_count=64)
        rows.append(row)
    result = {"passed": all(row["qualified"] for row in rows)
                         and len({row["selected_index"] for row in rows}) == 1,
              "models": [key], "candidates": 64, "methods": rows,
              "choice_sha256": digest(choice_path),
              "confirmation_queries": 0}
    save(target, result)
    if not result["passed"]:
        raise ArithmeticError("The exposed pipeline smoke failed. Preserve its records before diagnosis.")
    print("pipeline smoke", key, result["passed"], flush=True)
    return result


def confirmation(model, key, inputs):
    registration = freeze()
    registration_sha = digest(HOME / "registration_v1.json")
    choice = registration["development_choices"][key]
    for task in ("ioi", "colors"):
        for group in inputs["tasks"][task]["confirmation"]:
            folder = OUT / key / task / ("group_" + str(group["group"]).zfill(2))
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                for name, expected in read(folder / "complete.json")["files"].items():
                    if digest(ROOT / name) != expected:
                        raise ValueError("A completed workflow's observations changed.")
                continue
            banks = group_banks(model, key, task, group, folder)
            for fraction, masks in banks.items():
                canonical, _ = literal_bank(model, group["discovery"][0], masks,
                                             folder / ("canonical_" + str(fraction)),
                                             reference_profile=registration.get("canonical_audit_profile", "eager"))
                for count in BANK_SIZES:
                    for repetition in range(2):
                        methods = ("native", "compiled") if (group["group"] + repetition) % 2 == 0 else ("compiled", "native")
                        for method in methods:
                            config = choice[method]
                            name = "request_" + str(fraction) + "_" + str(count) + "_" + str(repetition) + "_" + method
                            measured_cell(model, group["discovery"][0], masks[:count], config["mode"], config["batch"],
                                          canonical[:count], folder / (name + ".json"),
                                          {"model": key, "task": task, "group": group["group"], "fraction": fraction,
                                           "candidates": count, "repetition": repetition, "method": method,
                                           "registration_sha256": registration_sha})
                if fraction in (.20, .50):
                    for repetition in range(2):
                        config = choice["shared"]
                        measured_cell(model, group["discovery"][0], masks, config["mode"], config["batch"],
                                      canonical, folder / ("shared_" + str(fraction) + "_" + str(repetition) + ".json"),
                                      {"model": key, "task": task, "group": group["group"], "fraction": fraction,
                                       "candidates": 1024, "repetition": repetition, "method": "shared",
                                       "registration_sha256": registration_sha})
                # Select denser/sparser circuits using both discovery contexts.
                behavior_path = folder / ("behavior_" + str(fraction) + ".json")
                if not behavior_path.exists():
                    second, _ = literal_bank(model, group["discovery"][1], masks,
                                              folder / ("canonical_second_" + str(fraction)),
                                              reference_profile=registration.get("canonical_audit_profile", "eager"))
                    targets = []
                    from .reference import native_reference
                    for record in group["discovery"]:
                        native = native_reference(model, record, [masks[0]])
                        a, b = record["labels"]
                        targets.append(float(native["full_logits"][a] - native["full_logits"][b]))
                    objective = np.mean((np.asarray([canonical, second]) - np.asarray(targets)[:, None])**2, axis=0)
                    selected = int(np.argmin(objective))
                    validation = validate_selected(model, group, masks[selected])
                    arrays_path = behavior_path.with_suffix(".npz")
                    save_arrays(arrays_path, selected_mask=masks[selected], objective=objective,
                                heldout_logits=validation["selected_logits"], full_logits=validation["full_logits"],
                                contrasts=validation["contrasts"], targets=validation["targets"])
                    save(behavior_path, {"selected_index": selected, "correctness": validation["correctness"],
                                         "arrays": str(arrays_path.relative_to(ROOT)), "arrays_sha256": digest(arrays_path)})
            for repetition in range(2):
                methods = ("native", "compiled", "shared", "shared_adaptive") if (group["group"] + repetition) % 2 == 0 else ("shared_adaptive", "shared", "compiled", "native")
                for method in methods:
                    with np.load(folder / "canonical_0.1.npz", allow_pickle=False) as arrays:
                        first_reference = arrays["contrasts"].copy()
                    with np.load(folder / "canonical_second_0.1.npz", allow_pickle=False) as arrays:
                        second_reference = arrays["contrasts"].copy()
                    selected_config = dict(choice["shared"] if method == "shared_adaptive" else choice[method])
                    selected_config["adaptive"] = method == "shared_adaptive"
                    complete_search(model, key, task, group, selected_config,
                                    folder / ("search_" + str(repetition) + "_" + method + ".json"),
                                    {"model": key, "task": task, "group": group["group"], "method": method,
                                     "repetition": repetition, "registration_sha256": registration_sha},
                                    banks[.10], np.asarray([first_reference, second_reference]))
            inventory = {str(path.relative_to(ROOT)): digest(path) for path in folder.iterdir()
                         if path.is_file() and path.name != "complete.json"}
            save(folder / "complete.json", {"complete": True, "model": key, "task": task,
                                           "group": group["group"], "files": inventory})
            print("confirmation group complete", key, task, group["group"], flush=True)


def main():
    from .model import load_model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("70m", "160m", "410m"), required=True)
    parser.add_argument("--stage", choices=("qualification", "development", "smoke", "ablations", "confirmation", "budget"), required=True)
    args = parser.parse_args()
    inputs = read(HOME / "inputs.json")
    model, tokenizer, metadata = load_model(args.model)
    save(OUT / args.model / "environment.json", metadata)
    save(OUT / args.model / "environment_history" / (args.stage + "_" + str(time.time_ns()) + ".json"), metadata)
    torch.set_num_threads(1)
    if args.stage == "budget":
        from .budget import run_budget
        run_budget(model, args.model, inputs)
    elif args.stage == "ablations":
        from .ablations import run_ablations
        run_ablations(model, args.model, inputs)
    elif args.stage == "smoke":
        pipeline_smoke(model, args.model, inputs)
    else:
        globals()[args.stage](model, args.model, inputs)


if __name__ == "__main__":
    main()
