"""Freeze one outcome-free, repeated-random-token copying competence task."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "artifacts/pythia_compiler_study_v1/induction_proposal_v1"
MODELS = ("70m", "160m", "410m")
COUNTS = {"DEV": 8, "TEST": 32}
NAMESPACE = "pythia_repeated_random_token_induction_v1"
BOS_ID = 0
PRIMARY_SOURCES = [
    {"title": "In-context Learning and Induction Heads", "authors": "Catherine Olsson et al.",
     "published": "2022-03-08", "type": "Original research article",
     "url": "https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/"},
    {"title": "transformer_lens.evals.induction_loss", "authors": "TransformerLens maintainers",
     "type": "Official implementation documentation",
     "url": "https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.evals.html#transformer_lens.evals.induction_loss"},
]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def immutable_save(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError("Preserve the existing prospective proposal; use a new version for changed inputs.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sample_ids(pool, stage, index, count=33):
    """SHA256 rejection sampling without replacement, independent of RNG libraries."""
    if stage not in COUNTS or not 0 <= index < COUNTS[stage]:
        raise ValueError("Unknown fixed stage or record index.")
    available = list(pool)
    if len(available) < count or len(set(available)) != len(available):
        raise ValueError("A distinct token pool large enough for the fixed draw is required.")
    selected, counter = [], 0
    while len(selected) < count:
        value = int.from_bytes(hashlib.sha256(f"{NAMESPACE}:{stage}:{index}:{counter}".encode()).digest(), "big")
        counter += 1
        limit = (1 << 256) - ((1 << 256) % len(available))
        if value >= limit:
            continue
        position = value % len(available)
        selected.append(available[position])
        available[position] = available[-1]
        available.pop()
    return selected


def make_record(pool, stage, index):
    draw = sample_ids(pool, stage, index)
    first, foil = draw[:32], draw[32]
    recipient = [BOS_ID] + first + first[:31]
    donor = recipient.copy()
    donor[32] = foil
    identity = hashlib.sha256(canonical({"stage": stage, "index": index,
                                        "input_ids": recipient, "donor_input_ids": donor}).encode()).hexdigest()
    return {"identity": identity, "cluster": identity, "stage": stage, "index": index,
            "first_block_ids": first, "input_ids": recipient, "donor_input_ids": donor,
            "labels": [first[31], foil], "recipient_target_label": first[31], "donor_target_label": foil,
            "sequence_length": 64, "first_difference": 32, "donor_edit_positions": [32],
            "second_repeat_length": 31, "target_source_index": 32, "bos_token_id": BOS_ID}


def common_pool():
    suite_path = ROOT / "configs/finite_change/pythia_scaling_v1.json"
    suite = read(suite_path)
    sources = {str(suite_path.relative_to(ROOT)): digest(suite_path),
               str(Path(__file__).resolve().relative_to(ROOT)): digest(__file__)}
    valid_sets, excluded, identities = [], set(), {}
    for key in MODELS:
        receipt_path = ROOT / "artifacts/pythia_compiler_study_v1" / (key + "_checkpoint_cache_v1.json")
        receipt = read(receipt_path)
        model = next(row for row in suite["models"] if row["repository"] == "EleutherAI/pythia-" + key)
        if (receipt["repository"] != model["repository"] or receipt["revision"] != model["immutable_revision"]
                or not receipt["official_weight_etag_matches_sha256"]):
            raise ValueError("The official pinned model/tokenizer receipt changed.")
        folder = (ROOT / receipt["local_directory"]).resolve()
        expected = (ROOT / "models" / ("pythia-" + key) / receipt["revision"]).resolve()
        if folder != expected:
            raise ValueError("Unexpected official tokenizer cache location.")
        sources[str(receipt_path.relative_to(ROOT))] = digest(receipt_path)
        cached = {}
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
            item = next(row for row in receipt["files"] if row["file"] == name)
            path = folder / name
            if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
                raise ValueError("Pinned tokenizer/configuration byte mismatch: " + name)
            sources[str(path.relative_to(ROOT))] = item["sha256"]
            cached[name] = read(path)
        tokenizer, config = cached["tokenizer.json"], cached["config.json"]
        vocab = tokenizer["model"]["vocab"]
        special_map, token_config = cached["special_tokens_map.json"], cached["tokenizer_config.json"]
        bos_text = special_map["bos_token"]
        if isinstance(bos_text, dict):
            bos_text = bos_text["content"]
        matches = [row for row in tokenizer.get("added_tokens", []) if row["id"] == BOS_ID]
        if (config.get("bos_token_id") != BOS_ID or config.get("eos_token_id") != BOS_ID
                or token_config.get("bos_token") != bos_text or token_config.get("eos_token") != bos_text
                or len(matches) != 1 or matches[0]["content"] != bos_text or not matches[0]["special"]):
            raise ValueError("The pinned native BOS/EOT identity differs across model/tokenizer files.")
        ids = set(vocab.values())
        ids.update(row["id"] for row in tokenizer.get("added_tokens", []))
        if any(type(value) is not int or value < 0 or value >= config["vocab_size"] for value in ids):
            raise ValueError("The common tokenizer has an out-of-model-vocabulary ID.")
        special = {row["id"] for row in tokenizer.get("added_tokens", []) if row.get("special")}
        for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
            value = config.get(name)
            if value is not None:
                special.update(value if isinstance(value, list) else [value])
        excluded.update(special)
        valid_sets.append(ids)
        identities[key] = {"repository": receipt["repository"], "revision": receipt["revision"],
                           "tokenizer_sha256": digest(folder / "tokenizer.json"),
                           "model_vocabulary_rows": config["vocab_size"],
                           "bos_token_id": BOS_ID, "eos_token_id": BOS_ID, "bos_token": bos_text,
                           "bos_verified_in_model_config_tokenizer_config_special_map_and_added_tokens": True}
    # The three official tokenizer vocabularies must assign the same bytes to
    # common IDs; requiring equal tokenizer files gives a stronger simple check.
    if len({value["tokenizer_sha256"] for value in identities.values()}) != 1:
        raise ValueError("This proposal requires byte-identical official tokenizers across the selected models.")
    pool = sorted(set.intersection(*valid_sets) - excluded)
    if len(pool) < 33:
        raise ValueError("Insufficient non-special common token IDs.")
    return pool, sorted(excluded), identities, sources


def validate_manifest(manifest, pool):
    if manifest["schema"] != "pythia_repeated_token_induction_inputs_v1" or set(manifest["records"]) != set(COUNTS):
        raise ValueError("Unexpected fixed induction input schema or cohort.")
    seen, sequences = set(), set()
    for stage, count in COUNTS.items():
        rows = manifest["records"][stage]
        if len(rows) != count:
            raise ValueError("Every planned DEV/TEST record must remain present.")
        for index, row in enumerate(rows):
            if row != make_record(pool, stage, index):
                raise ValueError("The format, deterministic draw, labels or single donor edit changed.")
            if row["identity"] in seen:
                raise ValueError("Repeated cohort identity.")
            seen.add(row["identity"])
            for field in ("input_ids", "donor_input_ids"):
                ids = tuple(row[field])
                if ids in sequences:
                    raise ValueError("Duplicate physical input across the frozen DEV/TEST cohorts.")
                sequences.add(ids)
    return {"DEV_pairs": 8, "TEST_pairs": 32, "distinct_physical_inputs": len(sequences),
            "duplicate_physical_inputs": 0, "token_rows": 64}


def prepare():
    pool, excluded, models, sources = common_pool()
    pool_record = {"schema": "pythia_induction_common_token_pool_v1", "ids": pool,
                   "excluded_special_ids": excluded, "models": models,
                   "selection": "All IDs in the intersection of the three byte-identical pinned official tokenizers, excluding special IDs. No frequency, text or outcome filtering."}
    immutable_save(HOME / "pool.json", pool_record)
    protocol = {"schema": "pythia_repeated_token_induction_proposal_v1", "format_name": "bos_distinct32_repeat31_v1",
                "model_keys": list(MODELS), "sequence_length": 64, "first_block_distinct_ids": 32,
                "second_block_ids": "first31 IDs of the first block", "prepend_bos": True,
                "bos_token_id": BOS_ID, "bos_token": "<|endoftext|>",
                "recipient_target": "32nd ID of the first block, omitted from the second block",
                "donor": "Change only input index32 (after BOS) to the independently drawn33rd distinct ID; target this foil",
                "sampling": {"namespace": NAMESPACE, "algorithm": "SHA256256-bit rejection sampling without replacement; deterministic swap-with-last removal", "draws_per_record": 33},
                "cohorts": COUNTS, "pool": {"path": str((HOME / "pool.json").relative_to(ROOT)), "sha256": digest(HOME / "pool.json")},
                "models": models, "sources": sources,
                "competence_gate": {"stage": "DEV", "required_complete_pairs": 8,
                                    "minimum_both_recipient_and_donor_unrestricted_top1_correct_pairs": 6,
                                    "all_native_records_finite_and_state_restored": True,
                                    "missing_or_failed_record": "Gate not passed; never omit the record from its denominator",
                                    "decision": "If all three models fail, stop this fixed-format branch. Passing permits only a separately frozen next-stage allocation; TEST remains unexecuted."},
                "primary_sources": PRIMARY_SOURCES,
                "literature_boundary": "Established random-token induction/copying task with verified native BOS/EOT. This fixed32+31/all-nonspecial-pool completion test is not an exact replication of the literature head evaluator, which uses other lengths and frequency restrictions.",
                "scope": "Native competence feasibility only, not proof of an induction head, new mechanism, novelty, causal intervention or performance benefit",
                "selection_by_outcomes": False, "new_intervention_backend": False,
                "prior_failed_tasks_preserved": True, "TEST_execution_authorized_by_this_protocol": False}
    immutable_save(HOME / "protocol.json", protocol)
    manifest = {"schema": "pythia_repeated_token_induction_inputs_v1", "protocol": protocol,
                "records": {stage: [make_record(pool, stage, index) for index in range(count)] for stage, count in COUNTS.items()}}
    inventory = validate_manifest(manifest, pool)
    immutable_save(HOME / "inputs.json", manifest)
    return manifest, inventory


if __name__ == "__main__":
    _, inventory = prepare()
    print(json.dumps({"prepared": True, "inventory": inventory, "model_or_gpu_calls": 0,
                      "TEST_model_outputs_queried": False}))
