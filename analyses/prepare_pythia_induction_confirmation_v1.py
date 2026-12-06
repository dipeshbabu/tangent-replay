"""Freeze outcome-free grouping and accounting before induction confirmation.

This preparation reads inputs and completed DEV competence receipts only.
TEST execution remains blocked until every code/profile/DEV-choice seal exists.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from analyses import prepare_pythia_induction_proposal_v1 as proposal
from analyses import run_pythia_induction_feasibility_v1 as competence
from analyses import pythia_induction_confirmation_contracts_v1 as contracts


ROOT = proposal.ROOT
HOME = ROOT / "artifacts/pythia_induction_compiler_confirmation_v1"


def digest(path):
    return proposal.digest(path)


def prepare():
    if "torch" in sys.modules:
        raise RuntimeError("Confirmation design preparation must not import Torch.")
    manifest = proposal.read(proposal.HOME / "inputs.json")
    pool = proposal.read(proposal.HOME / "pool.json")["ids"]
    inventory = proposal.validate_manifest(manifest, pool)
    groups = {"schema": "pythia_induction_confirmation_groups_v1", "task": "repeated_token_induction",
              "input_manifest_sha256": digest(proposal.HOME / "inputs.json"),
              "DEV": contracts.dev_groups(manifest["records"]["DEV"]),
              "CONFIRMATION": contracts.group_records(manifest["records"]["TEST"]),
              "grouping": "Unmodified TEST order; consecutive four records per group, first two discovery and next two heldout",
              "competence_or_effect_filtering": False}
    gates = {}
    for key in contracts.MODELS:
        path = competence.OUTPUT / key / "trial_v1/summary.json"
        summary = proposal.read(path)
        derived = competence.gate(summary["rows"])
        if derived != summary["gate"] or not derived["competence_gate_passed"] or derived["TEST_executed"]:
            raise ValueError("The completed DEV-only native competence gate is invalid or not passed: " + key)
        gates[key] = {"path": str(path.relative_to(ROOT)), "sha256": digest(path), "gate": derived}
    protocol = {
        "schema": "pythia_induction_compiler_confirmation_design_v1", "status": "design_frozen_execution_blocked",
        "models": list(contracts.MODELS), "task": manifest["protocol"]["format_name"],
        "cohorts": {"DEV_records": 8, "TEST_records": 32, "confirmation_groups": 8,
                    "discovery_per_group": 2, "heldout_per_group": 2, "selection_by_outcomes": False},
        "input_inventory": inventory, "DEV_competence": gates,
        "fractions": {"primary": .20, "descriptive": .50}, "bank_candidates": 1024,
        "proposal": {"ranking": "Frozen rank_nodes, five embedding-interpolation steps, discovery records only",
                     "generator": "Frozen exact-cardinality perturbed-ranking/uniform mixture",
                     "authoritative_streams": {"20_percent": contracts.CAP, "50_percent": 1024},
                     "fixed_bank": "First1024 rows of the authoritative stream; same masks/order/tie rule for all backends",
                     "objective": "Mean squared deviation of both discovery contrasts from their full-recipient native contrasts",
                     "tie_rule": "First NumPy argmin in preserved proposal order"},
        "shared_preparation": {"one_per_model_group": True,
                               "C": "Measured five-step ranking plus generation/storage-ready delivery of both authoritative proposal streams",
                               "phases_recorded": ["ranking", "proposal20_generation", "proposal50_generation"],
                               "reuse": "Completed authoritative scores/masks never regenerated for another method or repetition",
                               "charge": "Add the same measuredC exactly once to every backend complete-search and fixed-budget accounted total",
                               "clock_label": "Shared initializationI plus preparationC plus actual measured backend phases; not uninterrupted end-to-end wallclock",
                               "fixed_bank_request": "Bank is input: excludeC and label the request timing separately"},
        "warm_resident_initialization": {"before_any_timed_backend": True,
                                         "scope": "Fixed DEV native initializationI plus separately recorded offline numerical/resource qualificationQ before timing; no TEST data",
                                         "record_cost": "Measure common initializationI once and chargeI once to every reconstructed workflow/budget; record offline qualification/research auditQ separately without repeatedly charging it as setup",
                                         "native_math": "Original fixed FP32/eager kernels and originalT-row readout packing for every eligible arm",
                                         "method_startup": "Every timed workflow still charges its own controller/capture construction and cleanup",
                                         "interpretation": "No first timed arm uniquely pays shared library/context first-use costs; old head observations remain untouched/inconclusive"},
        "method_families": {"controls": list(contracts.CONTROLS), "treatment": contracts.TREATMENT,
                            "conditional_module": "routing_aware_atos.pythia_conditional_bank_v3",
                            "410_status": "Source bounds extended; native induction-profile qualification pending, not evidence of a pass",
                            "readout": "Same originalT-row normalized-state packing; original full native vocabulary matrix; no VMM/thin/approximate head"},
        "DEV_selection": {"chunks": list(contracts.CHUNKS), "all_cells_retained": True,
                          "calibration_group": "DEV group0: records0/1 discovery and2/3 validation, fixed by original order; no competence filter",
                          "profile_qualification": "All8 DEV contexts at original64-token geometry; fixed14-mask boundary bank and selected full-vocabulary accessor independently checked against original native references",
                          "qualified_only": "Numerical/state/resource eligibility; no positive-speed gate",
                          "measurements": "For every family/chunk: actual cold setupS, two sequential warm two-discovery-context chunk-pair times, selected-native/full-heldout/scoring/cleanup reserveV",
                          "capacity_prediction": "chunk*floor(max(0,60-C-I-S-V)/mean_warm_chunk_pair_time), capped at65536; same formula for every cell",
                          "latency_prediction": "I+C+S+(1024/chunk)*mean_warm_chunk_pair_time+V",
                          "latency": "Strongest eligible control family/chunk by the smallest DEV predicted accounted1024 workflow cost; treatment selected by identical rule",
                          "capacity": "Strongest eligible control family/chunk by largest DEV predicted qualified-pair capacity; treatment selected by identical rule",
                          "ties": "Larger validation reserveV, then declared family order and increasing chunk; no TEST outcomes or recalibration",
                          "freeze": "Source/profile/choice receipts for all three models required before any TEST query"},
        "confirmation": {"methods_per_endpoint": "DEV-selected strongest control and IF treatment, each with its frozen workload-specific chunk",
                         "timing_repetitions": 2, "method_order": "Mirrored within each group/fraction; no timing-based repetition removal",
                         "clock_phases": list(contracts.PHASES),
                         "accounted_total": "SharedI plus sharedC plus actual measured backend phases, not uninterrupted wallclock",
                         "primary_interval": "Frozen paired workflow percentile bootstrap, repetitions averaged within groups",
                         "confidence": contracts.CONFIDENCE, "model_comparisons": 3,
                         "secondary50": "Descriptive density/behavior only; no substitute primary endpoint",
                         "no_positive_speed_or_TEST_accuracy_admission": True},
        "fixed_budget": {"seconds": contracts.SECONDS, "fraction": .20, "candidate_cap": contracts.CAP,
                         "attempts_per_backend_per_group": 1,
                         "chunk_grid": list(contracts.CHUNKS), "common_budget": "Backend actual clock has60-C-I seconds",
                         "common_exhaustion": "IfC+I>=60, retainzero completed/qualified pairs for every method; no setup/evaluation",
                         "count_unit": "One mask evaluated on BOTH discovery prompts and independently qualified as a pair",
                         "selection": "Uses every completed pair, including ones later found unqualified; no post-audit filtering/reselection",
                         "qualified_capacity": "Independent paired reference checks plus budget/state/resource conformance and selected native validation",
                         "reserve": "Before each chunk require actual remaining60-C-I-backend_elapsed >= frozen meanDEVchunk_pair_time+V; V includes scoring, selected discovery/heldout native validation and cleanup. No TEST-time reserve/rate updates. Actual accounted overrun invalidates capacity admission and remains reported.",
                         "full_candidate_audit": "Original full native reference audit after production, outside the60s clock; reuse strict completed reference-cache entries and record its complete research cost",
                         "cap_policy": "Retain cap hits/censoring; no cap increases after TEST starts"},
        "validation": {"selected": "Independent original native full-vocabulary outputs, contrast/scaled norms/argmax and first-native-argmin selection checks",
                       "heldout": "Unrestricted selected/full-recipient/donor accuracy and contrast MSE, all records retained",
                       "tolerances": {"absolute_contrast": 1e-4, "scaled_infinity": 1e-4, "scaled_l2": 1e-4},
                       "state_resource": "Existing unchanged native identity and16MiB temporary-allocation restoration contract",
                       "reference_cache": "Full input/checkpoint/device/source/mask key equality after digest lookup; no oracle work repeated when terminal evidence exists"},
        "pending_TEST_seal": ["Final410-supported code and all method sources", "All DEV qualified profiles/initialization receipts",
                              "Strongest DEV choices and chunk receipts", "Exact final source/input/environment snapshot"],
        "prior_studies_changed": False,
        "novelty_boundary": "Standard GPU loops, exact rejection, induction benchmarks and native packing are not claimed as new algorithms",
    }
    protocol = json.loads(json.dumps(protocol))
    proposal.immutable_save(HOME / "groups.json", groups)
    proposal.immutable_save(HOME / "design.json", protocol)
    return groups, protocol


if __name__ == "__main__":
    groups, design = prepare()
    print(json.dumps({"prepared": True, "groups": len(groups["CONFIRMATION"]),
                      "TEST_model_queries": 0, "execution_status": design["status"]}))
