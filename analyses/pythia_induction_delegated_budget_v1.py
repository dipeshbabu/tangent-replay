"""Private-namespace delegation to the frozen budget production code.

The code object is unchanged. Its explicit dependency injections replace only
shared proposal recomputation and backend ownership/dispatch, while passing the
remaining measured backend deadline60-C-I. No registered module is mutated.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import types

import numpy as np

from analyses import pythia_induction_confirmation_contracts_v1 as rules
from analyses.pythia_induction_confirmation_cache_v1 import digest, save_json


ROOT = Path(__file__).resolve().parents[1]


def source_contract(production):
    """Inventory relevant literals/defaults as well as injectable globals."""
    source = inspect.getsource(production)
    tree = ast.parse(source)
    used_globals = set(production.__code__.co_names)
    required = {"rank_nodes", "make_bank", "seed_for", "prepare_context", "evaluate", "close_context",
                "native_reference", "save_arrays", "PHASES", "RESTORATION_ALLOWANCE"}
    if not required <= used_globals:
        raise ValueError("The delegated production dependency contract changed.")
    literals = sorted({repr(node.value) for node in ast.walk(tree) if isinstance(node, ast.Constant)})
    return {"function": production.__module__ + "." + production.__qualname__,
            "source_file": str(Path(inspect.getsourcefile(production)).relative_to(ROOT)),
            "source_sha256": digest(inspect.getsourcefile(production)),
            "function_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "defaults": repr(production.__defaults__), "literal_inventory": literals,
            "keyword_defaults": repr(production.__kwdefaults__),
            "required_global_reads": sorted(required),
            "injected_global_names": ["rank_nodes", "make_bank", "seed_for", "prepare_context", "evaluate",
                                      "close_context", "native_reference", "save_arrays"],
            "unchanged_global_constraints": {"PHASES": list(production.__globals__.get("PHASES", ())),
                                              "RESTORATION_ALLOWANCE": production.__globals__.get("RESTORATION_ALLOWANCE")},
            "code_object_reused": True, "registered_globals_mutated": False,
            "unchanged_hard_constraints": {"ranking_steps": 5, "discovery_contexts": 2, "heldout_contexts": 2,
                                           "selected_full_vocabulary_validation": True,
                                           "native_contrast_and_scaled_tolerance": 1e-4,
                                           "temporary_restoration_allowance_bytes": 16 * 1024**2}}


def clone_with_globals(function, overrides):
    """Reuse a code object in a private dependency namespace, never its module."""
    unknown = set(overrides) - set(function.__code__.co_names)
    if unknown:
        raise ValueError("Injected dependencies are not read by the original function: " + repr(sorted(unknown)))
    namespace = dict(function.__globals__)
    namespace.update(overrides)
    clone = types.FunctionType(function.__code__, namespace, function.__name__,
                               function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = dict(function.__kwdefaults__) if function.__kwdefaults__ else None
    return clone


def produce(model, key, stage, group, method, config, common, initialization_seconds,
            admission, path, final_seal_sha256, method_order, executor_type, *,
            workflow="fixed_budget", fraction=.20, initialization_record=None):
    """One actual production attempt; complete records are reused by old logic."""
    from analyses.run_pythia_induction_confirmation_v1 import common_exhausted_result

    if stage == "CONFIRMATION":
        from analyses.run_pythia_induction_confirmation_v1 import require_test_seal
        require_test_seal()

    cost = float(common["record"]["metadata"]["common_seconds"])
    header_path = Path(path).with_name(Path(path).stem + ".context.json")
    header = {"model": key, "stage": stage, "group": group["group"], "method": method,
              "config": config, "workflow": workflow, "fraction": fraction,
              "common_key": common["record"]["canonical_full_key"], "common_seconds": cost,
              "initialization_seconds": float(initialization_seconds), "initialization_record": initialization_record,
              "final_seal_sha256": final_seal_sha256}
    if header_path.exists():
        original = json.loads(header_path.read_bytes())
        expected = {**header, "initialization_seconds": original["initialization_seconds"],
                    "initialization_record": original["initialization_record"]}
        if original != expected:
            raise ValueError("A preserved production context changed source/input/configuration identity.")
        initialization_seconds = original["initialization_seconds"]
        initialization_record = original["initialization_record"]
    else:
        save_json(header_path, header)
    if workflow not in ("fixed_budget", "fixed_search") or fraction not in rules.FRACTIONS:
        raise ValueError("Unknown predeclared workflow or node fraction.")
    if workflow == "fixed_budget" and fraction != .20:
        raise ValueError("The fixed-budget population is20% only.")
    if workflow == "fixed_budget" and rules.budget_room(cost, initialization_seconds)["common_exhausted_budget"]:
        return {"delegated_production": None, "accounting": common_exhausted_result(cost, method, initialization_seconds),
                "initialization_record": initialization_record}
    from experiments.pythia_compiler_study import budget as frozen
    if (frozen.RESTORATION_ALLOWANCE != 16 * 1024**2
            or frozen.PHASES != ("ranking", "bank_generation", "preparation", "evaluation", "selection",
                                 "discovery_validation", "heldout_validation", "cleanup")):
        raise ValueError("The unchanged original production phase/resource constants changed.")

    if len(group["discovery"]) != 2 or len(group["heldout"]) != 2:
        raise ValueError("The delegated original production requires both fixed discovery/heldout pairs.")
    chunk = int(config["chunk"])
    if chunk not in rules.CHUNKS or method not in rules.METHODS:
        raise ValueError("The production choice is outside the DEV-frozen grid.")
    nodes = rules.MODEL_GEOMETRY[key]["layers"] * (rules.MODEL_GEOMETRY[key]["heads"] + 1)
    cap = rules.CAP if workflow == "fixed_budget" else 1024
    scores = common["arrays"]["scores"]
    masks = common["arrays"]["masks20" if fraction == .20 else "masks50"][:cap]
    if scores.shape != (nodes,) or masks.shape != (cap, nodes):
        raise ValueError("The authoritative common stream has different model/cap geometry.")
    holder = {"selected_mask": None}
    donor_logits = {"discovery": np.full((2, model.config.vocab_size), np.nan, dtype=np.float32),
                    "heldout": np.full((2, model.config.vocab_size), np.nan, dtype=np.float32)}
    disclosure = source_contract(frozen.production)

    def ranked(current_model, records, steps):
        if current_model is not model or records != group["discovery"] or steps != 5:
            raise ValueError("A delegated ranking call differs from its authoritative discovery contract.")
        return scores

    def proposed(requested_nodes, fraction, count, seed, ranking):
        expected_seed = rules.seed_for("induction_confirmation_v1", stage, key, group["group"], fixed_fraction)
        if (requested_nodes != nodes or fraction != fixed_fraction or count != cap or seed != expected_seed
                or not np.array_equal(ranking, scores)):
            raise ValueError("A delegated proposal call differs from the exact common stream.")
        return masks

    def study_seed(current_key, task, group_index, fraction):
        if (current_key, task, group_index, fraction) != (key, "induction", group["group"], fixed_fraction):
            raise ValueError("The delegated seed call is outside this fixed study.")
        return rules.seed_for("induction_confirmation_v1", stage, key, group_index, fraction)

    def prepare(current_model, record, mode):
        if current_model is not model or mode != method:
            raise ValueError("The production backend identity changed.")
        is_discovery = any(record is row or record == row for row in group["discovery"])
        initial = masks[:chunk] if is_discovery else holder["selected_mask"]
        if initial is None:
            raise ValueError("Heldout execution started before the exact discovery selection.")
        owner = executor_type(model, record, method, initial, chunk if is_discovery else 1)
        owner.prepare()
        return types.SimpleNamespace(owner=owner, clean_logits=owner.context.clean_logits)

    def evaluate(context, subset, mode, batch, **kwargs):
        if mode != method or batch != config["batch"]:
            raise ValueError("The delegated execution configuration changed.")
        if kwargs.get("return_logits", False):
            if len(subset) != 1:
                raise ValueError("Selected full-vocabulary access requires exactly one mask.")
            holder["selected_mask"] = np.asarray(subset, dtype=bool).copy()
            return context.owner.selected(subset[0])
        return context.owner.evaluate(subset)

    def close(context):
        return context.owner.close() if context is not None else {}

    def native(current_model, record, subset, **kwargs):
        """Reuse original literal code; observe its existing first donor forward."""
        seen = []

        def capture(module, args, output):
            if not seen:
                if not np.array_equal(args[0][0].detach().cpu().numpy(), record["donor_input_ids"]):
                    raise ValueError("The original native-reference first-forward donor contract changed.")
                seen.append(output.logits[0, -1].detach().cpu().numpy().copy())

        handle = current_model.register_forward_hook(capture)
        try:
            result = frozen.native_reference(current_model, record, subset, **kwargs)
        finally:
            handle.remove()
        for role in ("discovery", "heldout"):
            for index, expected in enumerate(group[role]):
                if expected is record or expected == record:
                    donor_logits[role][index] = seen[0]
        return result

    original_save = frozen.save_arrays

    def arrays(path, **values):
        original_save(path, **values, discovery_donor_logits=donor_logits["discovery"],
                      heldout_donor_logits=donor_logits["heldout"])

    delegated = clone_with_globals(frozen.production,
        dict(rank_nodes=ranked, make_bank=proposed, seed_for=study_seed,
             prepare_context=prepare, evaluate=evaluate, close_context=close,
             native_reference=native, save_arrays=arrays))
    fixed_fraction = fraction
    limits = {"candidate_cap": cap, "chunk_candidates": chunk, "fraction": fraction,
              "seconds_per_method": max(0., rules.SECONDS - cost - initialization_seconds)
                  if workflow == "fixed_budget" else 1e12}
    bounds = {"shared_chunk_seconds": float(np.mean(admission["warm_chunk_pair_seconds"])),
              "validation_reserve_seconds": admission["validation_reserve_seconds"],
              "rule": "Frozen DEVmean chunk-pair time plus measured validation/scoring/cleanup reserveV; no TEST update"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    record = delegated(model, key, "induction", group, method,
                       {"mode": method, "batch": config["batch"]}, limits, bounds,
                       Path(path), final_seal_sha256, method_order)
    accounting = rules.accounted_time(cost, record["seconds"], initialization_seconds)
    accounting["budget_conforms"] = accounting["accounted_complete_seconds"] <= rules.SECONDS if workflow == "fixed_budget" else None
    return {"delegated_production": record, "accounting": accounting,
            "initialization_record": initialization_record,
            "delegation_audit": {**disclosure,
                "injections": {"rank_nodes": "Exact authoritative completed5step scores; no gradient execution",
                               "make_bank": "Exact authoritative65536 prefix stream; no generation",
                               "seed_for": "Prospective study/stage namespace, explicitly checked against common stream",
                               "prepare_context/evaluate/close_context": "Owned DEV-qualified original/conditional adapters, full-vector selected accessor",
                               "native_reference": "Original literal function plus read-only donor-output observer, no math/forward added",
                               "save_arrays": "Original writer plus donor baselines only"},
                "limits_passed_to_original_code": limits, "bounds_passed_to_original_code": bounds,
                "workflow": workflow,
                "fixed_search_limit": "No effective deadline: original limit1e12 seconds, exact1024 candidate cap" if workflow == "fixed_search" else None,
                "registration_parameter_role": "Final new-study sealSHA, not mutation of the old primary registration",
                "hardcoded_ranking_and_generation_phases": "Actual tiny cache-access overhead remains in backend walltime; authoritativeC added separately exactly once"}}
