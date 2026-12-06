"""Prepare outcome-free public tasks and exact-cardinality candidate banks.

This module uses tokenizers and NumPy without importing Torch or executing a
model. Checkpoint-specific qualification remains the responsibility of the
native study runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "artifacts/pythia_compiler_study_v1/local_study_v1"
RESOURCES = ROOT / "artifacts/finite_change/circuit_completion/resources"
SEED = 761118
FRACTIONS = (0.05, 0.10, 0.20, 0.50)
BANK_SIZES = (256, 1024)
MODEL_GEOMETRY = {
    "70m": {"layers": 6, "heads": 8},
    "160m": {"layers": 12, "heads": 12},
    "410m": {"layers": 24, "heads": 16},
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(text, donor):
    return hashlib.sha256((text.strip() + "\0" + donor.strip()).encode()).hexdigest()


def seed_for(*parts):
    value = "\0".join(map(str, (SEED, *parts))).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")


def make_bank(nodes, fraction, count=1024, seed=SEED, ranking=None):
    """Create distinct masks at the nearest requested whole-node budget.

    A missing ranking produces uniform subsets. A supplied ranking uses the
    established mixture of perturbed top-ranked and uniform subsets. The
    ranking is discovery-derived and never uses held-out outcomes.
    """
    nodes, count = int(nodes), int(count)
    if nodes < 1 or count < 1 or not 0 <= fraction <= 1:
        raise ValueError("A positive bank and a valid node fraction are required.")
    keep = max(1, min(nodes, int(round(nodes * fraction))))
    if math.comb(nodes, keep) < count:
        raise ValueError("The requested budget has fewer distinct masks than the bank size.")
    if ranking is not None:
        from experiments.compiler_scale.protocol import candidate_bank

        scores = np.asarray(ranking, dtype=np.float64)
        if scores.shape != (nodes,) or not np.isfinite(scores).all():
            raise ValueError("The discovery ranking must contain one finite value per node.")
        # The legacy generator floors its fraction. Round once above and nudge
        # its input upward to preserve the exact integer budget under FP64.
        effective_fraction = np.nextafter(keep / nodes, 1.0)
        masks = candidate_bank(scores, effective_fraction, count, int(seed))
    else:
        rng = np.random.default_rng(seed)
        values, seen = [], set()
        for _ in range(max(100000, count * 64)):
            selected = rng.choice(nodes, keep, replace=False)
            mask = np.zeros(nodes, dtype=bool)
            mask[selected] = True
            packed = np.packbits(mask).tobytes()
            if packed not in seen:
                seen.add(packed)
                values.append(mask)
                if len(values) == count:
                    break
        if len(values) != count:
            raise RuntimeError("Distinct candidate generation exhausted its finite attempt count.")
        masks = np.asarray(values, dtype=bool)
    if masks.shape != (count, nodes) or not np.all(masks.sum(axis=1) == keep):
        raise ArithmeticError("Candidate generation changed the exact node budget.")
    if len({np.packbits(mask).tobytes() for mask in masks}) != count:
        raise ArithmeticError("A candidate bank contains duplicate masks.")
    return masks


def task_pool(task, split):
    """Reuse the public MIB IOI and answer-position/color counterfactuals."""
    if task == "ioi":
        name = "ioi_" + ("dev" if split == "validation" else split) + ".json"
        path = RESOURCES / name
        raw = json.loads(path.read_bytes())
    elif task == "colors":
        path = RESOURCES / ("mcqa_" + split + ".jsonl")
        raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        raise ValueError("Only public IOI and public color-copying tasks are supported.")
    rows = []
    for index, row in enumerate(raw):
        if task == "ioi":
            donor = row["s2_io_flip_counterfactual"]["prompt"]
            answers = [" " + row["choices"][row["answerKey"]],
                       " " + row["choices"][1 - row["answerKey"]]]
            cluster = identity(row["prompt"], donor)
        else:
            counter = row["answerPosition_color_counterfactual"]
            donor = counter["prompt"]
            answers = [" " + str(row["choices"]["label"][row["answerKey"]]),
                       " " + str(counter["choices"]["label"][counter["answerKey"]])]
            cluster = str(row["dataset_specific_id"])
        rows.append({"text": row["prompt"], "donor_text": donor,
                     "target_strings": answers, "cluster": cluster,
                     "identity": identity(row["prompt"], donor), "task": task,
                     "source_split": split, "source_row": index,
                     "source_path": path.relative_to(ROOT).as_posix()})
    return rows, path


def tokenize_record(source, tokenizers):
    encoded = {}
    for key, tokenizer in tokenizers.items():
        clean = tokenizer.encode(source["text"], add_special_tokens=False).ids
        donor = tokenizer.encode(source["donor_text"], add_special_tokens=False).ids
        labels = [tokenizer.encode(text, add_special_tokens=False).ids
                  for text in source["target_strings"]]
        if len(clean) != len(donor) or not 8 <= len(clean) <= 96:
            return None, "aligned_8_to_96_token_subset"
        if any(len(label) != 1 for label in labels) or labels[0] == labels[1]:
            return None, "distinct_single_token_answer_subset"
        if clean == donor:
            return None, "nonzero_intervention_subset"
        encoded[key] = (clean, donor, [label[0] for label in labels])
    first = next(iter(encoded.values()))
    if any(value != first for value in encoded.values()):
        return None, "cross_checkpoint_tokenization_mismatch"
    clean, donor, labels = first
    result = dict(source, input_ids=clean, donor_input_ids=donor, labels=labels)
    result["first_difference"] = next(index for index, pair in enumerate(zip(clean, donor))
                                      if pair[0] != pair[1])
    result["sequence_length"] = len(clean)
    return result, None


def draft_protocol():
    return {
        "schema": "pythia_local_study_protocol_v1",
        "status": "outcome_free_input_freeze",
        "seed": SEED,
        "models": MODEL_GEOMETRY,
        "tasks": ["ioi", "colors"],
        "development_groups_per_task": 2,
        "confirmation_groups_per_task": 8,
        "discovery_per_group": 2,
        "heldout_per_group": 2,
        "bank_sizes": list(BANK_SIZES),
        "node_fractions": list(FRACTIONS),
        "node_count_rounding": "Nearest integer, at least one retained node.",
        "timing_repetitions": 2,
        "candidate_generation": "Native five-step discovery node-gradient ranking with perturbed top-ranked and uniform subsets; uniform-only subsets are labeled explicitly if used.",
        "bank_timing_context": "First discovery context of each workflow at all eight bank-size/density conditions.",
        "primary_bank": {"task": "ioi", "candidates": 1024, "fraction": 0.10},
        "primary_search": "Both discovery contexts at 1024 candidates and 10% nodes; independent native selection validation and both held-out contexts are included.",
        "other_density_behavior": "Both discovery contexts select circuits at each density, reported separately from the primary complete-search clock.",
        "fixed_budget": {"seconds_per_method": 60, "fraction": 0.20,
                         "candidate_cap": 4096, "chunk_candidates": 64,
                         "cost_boundary": "Preparation, candidate evaluation, selection and independent native validation.",
                         "qualified_counts_required": True},
        "native_kernel": "Same eager attention kernel for paired methods.",
        "development_batch_grid": [1, 2, 4, 8, 16],
        "attention_and_mlp_branches": "Native parallel residual inputs are preserved.",
        "precision": "FP32",
        "tf32": False,
        "contrast_absolute_tolerance": 1e-4,
        "scaled_infinity_tolerance": 1e-4,
        "scaled_l2_tolerance": 1e-4,
        "restoration_allowance_bytes": 16 * 1024 ** 2,
        "statistical_unit": "Workflow group, with repetitions averaged within groups.",
        "primary_bank_intervals": "98.3333333333% paired intervals across three model comparisons, Bonferroni 95% family.",
        "search_intervals": "Exploratory paired workflow intervals with the same nominal individual coverage.",
        "confirmation_admission": "Numerical and resource qualification. A positive speedup or behavioral threshold is not required to run confirmation.",
        "proposal_outcomes": "Discovery-only node scores; held-out outcomes never enter proposals.",
        "structural_analysis": "CPU logical-operation sharing after whole-mask deduplication and excluding block-zero clean-input cache reuse; no latency inference.",
        "runtime_source_freeze": "Final runtime implementation and environment are bound before confirmation by the main runner.",
    }


def prepare():
    from tokenizers import Tokenizer

    if "torch" in sys.modules:
        raise RuntimeError("Input preparation must run without importing Torch.")
    destination = HOME / "inputs.json"
    if destination.exists():
        raise FileExistsError("The saved outcome-free cohort must be reused.")
    suite_path = ROOT / "configs/finite_change/pythia_scaling_v1.json"
    suite = json.loads(suite_path.read_bytes())
    specs = {row["repository"].split("pythia-")[1]: row for row in suite["models"]}
    tokenizers, tokenizer_records = {}, {}
    for key in MODEL_GEOMETRY:
        spec = specs[key]
        path = ROOT / "models" / ("pythia-" + key) / spec["immutable_revision"] / "tokenizer.json"
        tokenizers[key] = Tokenizer.from_file(str(path))
        tokenizer_records[key] = {"repository": spec["repository"], "revision": spec["immutable_revision"],
                                  "path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    pilot = json.loads((ROOT / "artifacts/pythia_compiler_study_v1/70m_native_gpu_smoke_v1.json").read_bytes())
    excluded_texts = {row["prompt"].strip() for row in pilot["rows"]}
    assigned, source_files, rejections = {}, {}, {}
    for task in ("ioi", "colors"):
        stages, used_clusters, used_texts = {}, set(), set(excluded_texts)
        for stage, split, groups in (("development", "train", 2), ("confirmation", "test", 8)):
            pool, path = task_pool(task, split)
            source_files[path.relative_to(ROOT).as_posix()] = digest(path)
            order = sorted(range(len(pool)), key=lambda index: seed_for(task, stage, index))
            values, reasons = [], {}
            for index in order:
                source = pool[index]
                if source["cluster"] in used_clusters or any(source[key].strip() in used_texts
                                                            for key in ("text", "donor_text")):
                    reasons["already_assigned_or_pilot"] = reasons.get("already_assigned_or_pilot", 0) + 1
                    continue
                record, reason = tokenize_record(source, tokenizers)
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
                    continue
                values.append(record)
                used_clusters.add(source["cluster"])
                used_texts.update((source["text"].strip(), source["donor_text"].strip()))
                if len(values) == groups * 4:
                    break
            if len(values) != groups * 4:
                raise ValueError(f"Insufficient jointly eligible public {task} {stage} records: {len(values)}/{groups * 4}.")
            stages[stage] = [{"group": group, "discovery": values[4 * group:4 * group + 2],
                              "heldout": values[4 * group + 2:4 * group + 4]}
                             for group in range(groups)]
            rejections[task + "/" + stage] = reasons
        assigned[task] = stages
    protocol = draft_protocol()
    result = {"schema": "pythia_public_mib_inputs_v1", "seed": SEED, "tasks": assigned,
              "tokenizers": tokenizer_records, "source_files": source_files,
              "model_suite_sha256": digest(suite_path), "input_module_sha256": digest(__file__),
              "token_rejections": rejections, "assignment_uses_model_outputs": False,
              "tokenization": "Native tokenizer JSON, no added BOS, aligned unpadded donor, distinct single-token targets.",
              "shared_contexts_across_models": True, "independent_groups_per_task": 8,
              "development_and_confirmation_clusters_disjoint": True,
              "pythia_pilot_texts_excluded": True, "protocol": protocol}
    HOME.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    protocol_path = HOME / "protocol_input_freeze_v1.json"
    with protocol_path.open("x", encoding="utf-8") as stream:
        json.dump(dict(protocol, inputs_sha256=digest(destination), input_module_sha256=digest(__file__)), stream, indent=2)
        stream.write("\n")
    print(json.dumps({"inputs": str(destination), "tasks": list(assigned), "confirmation_groups_per_task": 8,
                      "records_per_task": 40, "torch_imported": "torch" in sys.modules}))


def sharing_opportunity(masks, layers, heads, sequence_length, first_difference):
    """Count conservative structural reuse under parallel residual semantics.

    Canonical integer identities come from full tuple equality. Python hash
    collisions cannot equate unequal tuples. Per-layer interning bounds host
    memory while retaining all equality information needed by later layers.
    """
    masks = np.asarray(masks, dtype=bool)
    nodes = layers * (heads + 1)
    if masks.ndim != 2 or masks.shape[1] != nodes:
        raise ValueError("Mask shape does not match the declared component geometry.")
    if not 0 <= first_difference < sequence_length:
        raise ValueError("A nonidentical aligned input pair is required.")
    distinct, seen = [], set()
    for mask in masks:
        key = np.packbits(mask).tobytes()
        if key not in seen:
            seen.add(key)
            distinct.append(mask)
    programs = np.asarray(distinct, dtype=bool)
    count = len(programs)
    last_attention = np.full(count, -1, dtype=int)
    for layer in range(layers):
        offset = layer * (heads + 1)
        last_attention[programs[:, offset:offset + heads].any(axis=1)] = layer
    residual = np.broadcast_to(np.arange(sequence_length, dtype=np.int64), (count, sequence_length)).copy()
    next_identity = sequence_length
    layer_counts = []
    for layer in range(layers):
        identities = {}

        def intern(key):
            nonlocal next_identity
            existing = identities.get(key)
            if existing is None:
                existing = next_identity
                next_identity += 1
                identities[key] = existing
            return existing

        offset = layer * (heads + 1)
        next_residual = np.empty_like(residual)
        attention_signatures, mlp_signatures = set(), set()
        expanded_attention = expanded_mlp = 0
        for candidate in range(count):
            head_bits = programs[candidate, offset:offset + heads]
            packed_heads = np.packbits(head_bits).tobytes()
            retain_attention = bool(head_bits.any())
            retain_mlp = bool(programs[candidate, offset + heads])
            prefix_identity = -1
            for token in range(sequence_length):
                input_identity = int(residual[candidate, token])
                prefix_identity = intern(("attention_prefix", prefix_identity, input_identity))
                if token < first_difference:
                    next_residual[candidate, token] = intern(("unchanged_prefix_residual", token))
                    continue
                if retain_attention:
                    attention = intern(("heads", token, packed_heads, prefix_identity))
                else:
                    attention = intern(("donor_attention", token))
                if retain_mlp:
                    mlp = intern(("mlp", input_identity))
                    live = layer < last_attention[candidate] or token == sequence_length - 1
                    if live:
                        expanded_mlp += 1
                        mlp_signatures.add(input_identity)
                else:
                    mlp = intern(("donor_mlp", token))
                next_residual[candidate, token] = intern(("residual_merge", input_identity, attention, mlp))
            if retain_attention:
                expanded_attention += 1
                attention_signatures.add(prefix_identity)
        layer_counts.append({"layer": layer, "attention_expanded": expanded_attention,
                             "attention_unique": len(attention_signatures), "mlp_rows_expanded": expanded_mlp,
                             "mlp_rows_unique": len(mlp_signatures)})
        residual = next_residual

    def summarize(rows, expanded_key, unique_key):
        expanded = sum(row[expanded_key] for row in rows)
        unique = sum(row[unique_key] for row in rows)
        return {"expanded": expanded, "unique": unique,
                "sharing_opportunity": 1 - unique / expanded if expanded else 0.0}

    return {"candidate_rows": len(masks), "distinct_masks": count, "whole_mask_duplicates_removed": len(masks) - count,
            "sequence_length": sequence_length, "first_difference": first_difference,
            "attention_programs": summarize(layer_counts, "attention_expanded", "attention_unique"),
            "mlp_rows": summarize(layer_counts, "mlp_rows_expanded", "mlp_rows_unique"),
            "beyond_initial_input_cache": {
                "attention_programs": summarize(layer_counts[1:], "attention_expanded", "attention_unique"),
                "mlp_rows": summarize(layer_counts[1:], "mlp_rows_expanded", "mlp_rows_unique")},
            "per_layer": layer_counts,
            "interpretation": "Logical operation counts under conservative structural equality. Block-zero work is excluded from the additional-sharing metric because clean traces can already supply those outputs. The metric does not predict latency.",
            "collision_safe_equality": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare",))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()


if __name__ == "__main__":
    main()
