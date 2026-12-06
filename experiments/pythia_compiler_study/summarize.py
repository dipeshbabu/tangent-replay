"""Summarize complete and incomplete saved Pythia study records on the CPU."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .inputs import FRACTIONS, BANK_SIZES, ROOT
from .statistics import count_ratio_interval, paired_interval


CONFIDENCE = 0.9833333333333333


def _group_timing(groups, kind, fraction=None, candidates=None, method_roles=("native", "compiled")):
    native, compiled, group_rows = [], [], []
    all_qualified = True
    expected_groups = list(range(8))
    group_ids = [group["group"] for group in groups]
    all_complete = group_ids == expected_groups
    for group in groups:
        cells = group[kind]
        if kind == "bank_cells":
            cells = [cell for cell in cells if cell.get("fraction") == fraction and cell.get("candidates") == candidates]
        values, complete, qualified = {}, True, True
        for role, method in zip(("native", "compiled"), method_roles):
            selected = [cell for cell in cells if cell.get("method") == method]
            valid_grid = len(selected) == 2 and sorted(cell.get("repetition") for cell in selected) == [0, 1]
            method_complete = valid_grid and all(cell.get("completed") and isinstance(cell.get("seconds"), (int, float))
                                                and np.isfinite(cell["seconds"]) for cell in selected)
            values[role] = float(np.mean([cell["seconds"] for cell in selected])) if method_complete else None
            complete = complete and method_complete
            qualified = qualified and method_complete and all(cell.get("qualified") is True for cell in selected)
        if kind == "search_cells":
            qualified = qualified and group.get("search_selections_equal") is True
        all_complete = all_complete and complete
        all_qualified = all_qualified and qualified
        group_rows.append({"group": group["group"], "native_seconds": values["native"],
                           "compiled_seconds": values["compiled"], "completed": bool(complete),
                           "qualified": bool(qualified)})
        if complete:
            native.append(values["native"])
            compiled.append(values["compiled"])
    description = None
    if all_complete:
        mean_native, mean_compiled = float(np.mean(native)), float(np.mean(compiled))
        description = {"mean_native_seconds": mean_native, "mean_compiled_seconds": mean_compiled,
                       "paired_mean_difference_seconds": float(np.mean(np.asarray(compiled) - native)),
                       "elapsed_time_reduction_percent": 100 * (1 - mean_compiled / mean_native) if mean_native else None,
                       "independent_groups": 8,
                       "qualification": "all_qualified" if all_qualified else "includes_unqualified_executions"}
    return {"complete": bool(all_complete), "qualified": bool(all_complete and all_qualified),
            "groups": group_rows, "descriptive": description,
            "native_group_means": native if all_complete else None,
            "compiled_group_means": compiled if all_complete else None}


def _timing_result(groups, kind, inferential_gate, fraction=None, candidates=None, descriptive_only=False,
                   method_roles=("native", "compiled")):
    value = _group_timing(groups, kind, fraction, candidates, method_roles)
    estimate = None
    if inferential_gate and value["qualified"] and not descriptive_only:
        estimate = paired_interval(value["native_group_means"], value["compiled_group_means"], confidence=CONFIDENCE)
    status = ("qualified_paired_estimate" if estimate is not None else "complete_unqualified_descriptive"
              if value["complete"] else "incomplete")
    if value["complete"] and value["qualified"] and descriptive_only:
        status = "complete_descriptive"
    elif value["complete"] and value["qualified"] and not inferential_gate:
        status = "complete_with_unverified_provenance_or_qualification"
    result = {"status": status, "complete": value["complete"], "qualified": value["qualified"],
              "registered_estimate": estimate, "descriptive": value["descriptive"], "groups": value["groups"],
              "method_roles": {"native_time_field": method_roles[0], "compiled_time_field": method_roles[1]}}
    if fraction is not None:
        result.update(fraction=fraction, candidates=candidates)
    return result


def _density_behavior(groups, fraction):
    rows = []
    for group in groups:
        observed = [row for row in group["behavior"] if row["fraction"] == fraction]
        if len(observed) != 1:
            rows.append({"group": group["group"], "completed": False})
        else:
            rows.append(dict(observed[0], group=group["group"]))
    complete = [row["group"] for row in rows] == list(range(8)) and all(row["completed"] for row in rows)
    aggregate = None
    if complete:
        prompts = sum(row["prompts"] for row in rows)
        selected = sum(row["selected_correct"] for row in rows)
        full = sum(row["full_correct"] for row in rows)
        aggregate = {"selected_correct": selected, "full_correct": full, "heldout_prompts": prompts,
                     "selected_accuracy": selected / prompts if prompts else None,
                     "full_model_accuracy": full / prompts if prompts else None,
                     "mean_contrast_mse": float(np.mean([row["contrast_mse"] for row in rows])),
                     "independent_groups": 8}
    return {"fraction": fraction, "status": "complete_native_behavior" if complete else "incomplete",
            "aggregate": aggregate, "groups": rows}


def _sharing_timing(groups, kind, gate, fraction=None):
    relabeled = []
    for group in groups:
        extension_key = "shared_bank_cells" if kind == "bank_cells" else "shared_search_cells"
        cells = [cell for cell in group[kind] if cell.get("method") == "compiled"]
        cells += group.get(extension_key, [])
        relabeled.append(dict(group, **{kind: cells},
                              search_selections_equal=group.get("shared_search_selections_equal")))
    result = _timing_result(relabeled, kind, gate, fraction=fraction,
                            candidates=1024 if fraction is not None else None,
                            method_roles=("compiled", "shared"))
    result["evidence_role"] = "Prospectively declared exploratory structural-sharing extension"
    return result


def _adaptive_timing(groups, baseline, gate):
    relabeled, work = [], []
    for group in groups:
        ordinary = group.get("shared_search_cells", []) if baseline == "shared" else group["search_cells"]
        cells = [cell for cell in ordinary if cell.get("method") == baseline]
        adaptive = group.get("adaptive_search_cells", [])
        cells += adaptive
        relabeled.append(dict(group, search_cells=cells,
                              search_selections_equal=group.get("adaptive_search_selections_equal")))
        work.append({"group": group["group"], "repetitions": [
            {"repetition": cell["repetition"], "qualified": cell["qualified"], "work": cell.get("adaptive")}
            for cell in adaptive]})
    result = _timing_result(relabeled, "search_cells", gate, method_roles=(baseline, "shared_adaptive"))
    result["evidence_role"] = "Prospectively declared exploratory exact-rejection search extension"
    result["adaptive_work_counts"] = work
    result["work_count_interpretation"] = "Candidate decisions and executed candidate-prompt evaluations are distinct; missing raw contrasts remain unexecuted observations."
    return result


def _budget_comparison(groups, baseline, candidate, gate):
    rows, baseline_counts, candidate_counts = [], [], []
    all_complete = [group["group"] for group in groups] == list(range(8))
    all_qualified = True
    for group in groups:
        by_method = {cell["method"]: cell for cell in group["cells"]}
        first, second = by_method.get(baseline), by_method.get(candidate)
        complete = bool(first and second and first["present"] and second["present"]
                        and first["finalized"] and second["finalized"]
                        and first["completed_candidates"] is not None and second["completed_candidates"] is not None)
        qualified = complete and first["qualified"] and second["qualified"] and group["proposal_banks_equal"]
        rows.append({"group": group["group"], "completed": complete, "qualified": bool(qualified),
                     "baseline_candidates": first["completed_candidates"] if first else None,
                     "candidate_candidates": second["completed_candidates"] if second else None,
                     "baseline_cap_hit": first.get("cap_hit") if first else None,
                     "candidate_cap_hit": second.get("cap_hit") if second else None})
        all_complete = all_complete and complete
        all_qualified = all_qualified and qualified
        if complete:
            baseline_counts.append(first["completed_candidates"])
            candidate_counts.append(second["completed_candidates"])
    description = estimate = None
    if all_complete:
        first, second = sum(baseline_counts), sum(candidate_counts)
        description = {"total_baseline_candidates": first, "total_candidate_candidates": second,
                       "observed_ratio": second / first if first else None,
                       "baseline_cap_hits": sum(row["baseline_cap_hit"] for row in rows),
                       "candidate_cap_hits": sum(row["candidate_cap_hit"] for row in rows),
                       "independent_groups": 8,
                       "qualification": "all_qualified" if all_qualified else "includes_unqualified_executions"}
        if all_qualified and gate:
            estimate = count_ratio_interval(baseline_counts, candidate_counts, confidence=CONFIDENCE)
    return {"baseline": baseline, "candidate": candidate, "complete": bool(all_complete),
            "all_groups_qualified": bool(all_complete and all_qualified),
            "registered_estimate": estimate, "descriptive": description, "groups": rows,
            "statistics_field_roles": {"native": baseline, "compiled": candidate},
            "interpretation": "Counts follow the registered time budget, candidate cap and shared admission rule. Unqualified or missing groups suppress population inference."}


def summary_from_audit(report):
    """Return summaries while retaining missing and unqualified workflow cells."""
    result = {"schema": "pythia_local_study_summary_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "confirmation_status": report["confirmation_status"], "study_complete": report["study_complete"],
              "main_grid_complete": report["main_grid_complete"], "integrity_passed": report["integrity_passed"],
              "confidence": CONFIDENCE, "models": {}, "budget": report.get("budget"),
              "sharing_extension_protocol": report.get("sharing_extension_protocol"),
              "adaptive_extension_protocol": report.get("adaptive_extension_protocol"),
              "missing_paths": report.get("missing_paths", []), "integrity_failures": report.get("integrity_failures", []),
              "verified_preserved_source_uses": report.get("verified_preserved_source_uses", []),
              "scope": "Three local Pythia checkpoints. Repetitions are averaged within each workflow before paired inference.",
              "incomplete_or_failed_cell_policy": "No workflow or method is removed. Registered estimates remain null when their own qualification or provenance gate fails."}
    for key, model in report["models"].items():
        gate = report["integrity_passed"] and model["qualification"]["selected_modes_passed"]
        tasks = {}
        for task, values in model["tasks"].items():
            groups = values["groups"]
            primary = _timing_result(groups, "bank_cells", gate, fraction=.10, candidates=1024,
                                     descriptive_only=task != "ioi")
            search = _timing_result(groups, "search_cells", gate)
            if task != "ioi":
                primary["evidence_role"] = "descriptive_secondary_task"
                primary["registered_estimate"] = None
            else:
                primary["evidence_role"] = "primary_1024_candidate_10_percent_bank"
            search["evidence_role"] = "exploratory_complete_search"
            tasks[task] = {
                "primary_bank": primary,
                "complete_search": search,
                "density_requests": [_timing_result(groups, "bank_cells", gate, fraction=fraction, candidates=count, descriptive_only=True)
                                     for fraction in FRACTIONS for count in BANK_SIZES],
                "native_selected_circuit_behavior": [_density_behavior(groups, fraction) for fraction in FRACTIONS],
                "shared_requests": [_sharing_timing(groups, "bank_cells", gate and model["qualification"].get("shared_mode_passed", False), fraction)
                                    for fraction in (.20, .50)],
                "shared_complete_search": _sharing_timing(groups, "search_cells", gate and model["qualification"].get("shared_mode_passed", False)),
                "adaptive_vs_shared_search": _adaptive_timing(groups, "shared", gate and model["qualification"].get("shared_mode_passed", False)),
                "combined_vs_compiled_search": _adaptive_timing(groups, "compiled", gate and model["qualification"].get("shared_mode_passed", False)),
            }
        observed = model["development_cells"]
        result["models"][key] = {"qualification": model["qualification"],
                                 "qualification_receipts": model.get("qualification_receipts", {}),
                                 "selected_execution_configurations": {role: model["development_choice"].get(role)
                                                                        for role in ("native", "compiled", "shared")}
                                                                        if model.get("development_choice") else {},
                                 "previous_development_choice": model.get("previous_development_choice"),
                                 "development_status": model.get("development_status"),
                                 "development_screen": {"observed_cells": len(observed),
                                                        "completed_cells": sum(row["completed"] for row in observed),
                                                        "qualified_cells": sum(row["qualified"] for row in observed),
                                                        "selection": model["development_choice"], "cells": observed,
                                                        "evidence_role": "Development diagnostics with failed cells retained"},
                                 "archived_development_trials": model.get("archived_development_trials", []),
                                 "tasks": tasks}
        budget_model = report.get("budget", {}).get("models", {}).get(key)
        if budget_model:
            budgets = {}
            for task, values in budget_model["tasks"].items():
                budgets[task] = {
                    "compiled_vs_native": _budget_comparison(values["groups"], "native", "compiled", gate),
                    "shared_vs_compiled": _budget_comparison(values["groups"], "compiled", "shared",
                                                              gate and model["qualification"].get("shared_mode_passed", False)),
                    "raw_method_groups": values["groups"],
                }
            result["models"][key]["fixed_budget"] = budgets
    return result


def summarize(root=ROOT, audit_report=None):
    if audit_report is None:
        from analyses.audit_pythia_local_study_v1 import audit
        audit_report = audit(root)
    return summary_from_audit(audit_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.audit.read_bytes()) if args.audit is not None else None
    result = summarize(args.root, report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("confirmation_status", "main_grid_complete", "study_complete", "integrity_passed")}))


if __name__ == "__main__":
    main()
