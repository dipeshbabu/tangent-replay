"""Saved-evidence-only induction summaries; incomplete groups are retained."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analyses import pythia_induction_confirmation_contracts_v1 as rules
from analyses.pythia_induction_confirmation_cache_v1 import digest


ROOT = Path(__file__).resolve().parents[1]


def behavior(record, group):
    production = record["delegated_production"]
    if production is None or production["selected_index"] is None:
        return {"available": False, "heldout_count": 2, "selected": None, "full": None, "donor": None}
    path = ROOT / production["arrays"]
    if digest(path) != production["arrays_sha256"]:
        raise ValueError("Saved selected native outputs changed.")
    with np.load(path, allow_pickle=False) as saved:
        selected = saved["heldout_native_logits"]
        full = saved["full_heldout_logits"]
        donor = saved["heldout_donor_logits"]
        if not all(np.isfinite(array).all() for array in (selected, full, donor)):
            return {"available": False, "heldout_count": 2, "reason": "Nonfinite/incomplete native output evidence"}
        target = np.asarray([row["labels"][0] for row in group["heldout"]])
        labels = [row["labels"] for row in group["heldout"]]

        def contrasts(values):
            return np.asarray([float(row[first] - row[second]) for row, (first, second) in zip(values, labels)])

        return {"available": True, "heldout_count": 2,
            "selected": int((selected.argmax(1) == target).sum()),
            "full": int((full.argmax(1) == target).sum()),
            "donor": int((donor.argmax(1) == target).sum()),
            "selected_contrast_MSE_to_full": float(np.mean((contrasts(selected) - contrasts(full))**2)),
            "donor_contrast_MSE_to_full": float(np.mean((contrasts(donor) - contrasts(full))**2)),
            "accuracy_metric": "Unrestricted original full-vocabulary argmax; no forced two-answer substitution"}


def summarize(rows, groups):
    """Require every declared cell before paired population intervals."""
    expected_fixed = {(g, f, r, role) for g in range(8) for f in rules.FRACTIONS
                      for r in range(2) for role in ("control", "treatment")}
    fixed = {(row["group"], row["fraction"], row["repetition"], row["role"]): row
             for row in rows if "search" in row}
    budgets = {(row["group"], row["role"]): row for row in rows if "budget" in row}
    expected_budgets = {(g, role) for g in range(8) for role in ("control", "treatment")}
    complete = set(fixed) == expected_fixed and set(budgets) == expected_budgets
    if len(fixed) != sum("search" in row for row in rows) or len(budgets) != sum("budget" in row for row in rows):
        raise ValueError("Duplicate declared workflow endpoints cannot be counted as replications.")
    result = {"complete_allocation": complete, "fixed_cells": len(fixed), "planned_fixed_cells": len(expected_fixed),
              "budget_cells": len(budgets), "planned_budget_cells": len(expected_budgets),
              "independent_groups": 8, "fixed_repetitions_per_group": 2, "budget_attempts_per_group": 1,
              "confidence": rules.CONFIDENCE, "paired_intervals": {}, "heldout_behavior": []}
    if not complete:
        result["interval_status"] = "Suppressed: incomplete allocation; no successful-subset estimate"
        return result
    for endpoint in ("bank", "search"):
        selected = [fixed[(g, .20, r, role)][endpoint] for g in range(8) for r in range(2) for role in ("control", "treatment")]
        qualified = all(row.get("qualified" if endpoint == "bank" else "qualified_workflow") for row in selected)
        if not qualified:
            result["paired_intervals"][endpoint] = {"available": False, "reason": "One or more declared cells failed qualification; all remain reported"}
            continue
        times = {}
        for role in ("control", "treatment"):
            times[role] = []
            for g in range(8):
                values = [fixed[(g, .20, r, role)][endpoint] for r in range(2)]
                elapsed = [row["accounted_request_seconds"] if endpoint == "bank"
                           else row["accounting"]["accounted_complete_seconds"] for row in values]
                times[role].append(float(np.mean(elapsed)))
        result["paired_intervals"][endpoint] = {"available": True, "group_seconds": times,
            "interval": rules.timing_summary(times["control"], times["treatment"]),
            "clock": "I+B fixed-bank request" if endpoint == "bank" else "I+C+B reconstructed complete search"}
    eligible = all(row["budget"]["qualified_workflow"] or row["budget"]["delegated_production"] is None
                   for row in budgets.values())
    counts = {role: [budgets[(g, role)]["budget"]["qualified_capacity"] for g in range(8)]
              for role in ("control", "treatment")}
    result["paired_intervals"]["capacity"] = {"available": eligible, "counts": counts,
        "interval": rules.capacity_summary(counts["control"], counts["treatment"]) if eligible else None,
        "reason": "Every common-exhausted zero retained" if eligible else "Failed/overrun outcomes retained as0; inferential interval suppressed, no successful-subset estimate"}
    for g in range(8):
        for fraction in rules.FRACTIONS:
            for role in ("control", "treatment"):
                first = fixed[(g, fraction, 0, role)]["search"]
                second = fixed[(g, fraction, 1, role)]["search"]
                a, b = first["delegated_production"], second["delegated_production"]
                same = a is not None and b is not None and a["selected_index"] == b["selected_index"]
                result["heldout_behavior"].append({"group": g, "fraction": fraction, "role": role,
                    "selection_same_across_repetitions": same, "behavior": behavior(first, groups[g])})
    result["interval_status"] = "All declared units retained; paired inference only where complete qualification permits"
    return result
