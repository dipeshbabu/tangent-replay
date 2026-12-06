"""Freeze fresh groups for the Phi-2 fixed-budget superiority test."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from experiments.phi2_color_target_protocol import load_prior
from experiments.pythia_compiler_study.inputs import digest, seed_for, task_pool, tokenize_record

DEADLINE = 90
DENSITY = 0.20
CAP = 8192
PROFILES = [["nnsight_graph", 1], ["packed_graph", 128]]
TEMPLATES = 9
GROUPS_PER_TEMPLATE = 2
HELDOUT = 12


def signatures(record):
    return {tuple(record["input_ids"]), tuple(record["donor_input_ids"])}


def prior_signatures(value):
    if isinstance(value, dict):
        if {"input_ids", "donor_input_ids"} <= value.keys():
            yield from signatures(value)
        else:
            for field in value.values():
                yield from prior_signatures(field)
    elif isinstance(value, list):
        for item in value:
            yield from prior_signatures(item)


def prepare(tokenizer_path, prior_paths, pilot_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    seen = set()
    for path in prior_paths:
        seen.update(prior_signatures(load_prior(path)))
    pilot = load_prior(pilot_path)["pilot"]
    seen.update(prior_signatures(pilot))
    pool, source = task_pool("ioi", "test")
    raw = json.loads(source.read_bytes())
    buckets = defaultdict(list)
    for row in pool:
        record, _ = tokenize_record(row, {"phi-2": tokenizer})
        if record is not None and seen.isdisjoint(signatures(record)):
            buckets[raw[record["source_row"]]["template"]].append(record)
    if len(buckets) != TEMPLATES:
        raise ValueError("Every public IOI test template must have fresh rows")

    templates = sorted(buckets, key=lambda key: seed_for("phi2-superiority-template-v1", key))
    indexed = {}
    size = HELDOUT + 2
    for template in templates:
        items = sorted(buckets[template], key=lambda row: seed_for("phi2-superiority-input-v1", row["identity"]))
        selected = []
        for row in items:
            keys = signatures(row)
            if seen.isdisjoint(keys):
                selected.append(row)
                seen.update(keys)
            if len(selected) == GROUPS_PER_TEMPLATE * size:
                break
        if len(selected) != GROUPS_PER_TEMPLATE * size:
            raise ValueError(f"Insufficient unused records for template {template!r}")
        indexed[template] = [selected[i:i + size] for i in range(0, len(selected), size)]
    groups = []
    for replica in range(GROUPS_PER_TEMPLATE):
        for template in templates:
            selected = indexed[template][replica]
            groups.append({"group": len(groups), "template": template, "replica": replica,
                           "discovery": selected[:2], "heldout": selected[2:]})
    return {
        "model": "microsoft/phi-2", "revision": "810d367871c1d460086d9f82db8696f2e0a0fcd0",
        "task": "MIB IOI", "tokenizer_sha256": digest(tokenizer_path), "test_source_sha256": digest(source),
        "prior_assignments": {path.as_posix(): digest(path) for path in prior_paths},
        "pilot_input_sha256": digest(pilot_path), "pilot": pilot, "groups": groups,
        "assignment_uses_model_outputs": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("excluded", type=Path, nargs="+")
    args = parser.parse_args()
    assignment = prepare(args.tokenizer, args.excluded, args.pilot)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(assignment, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
