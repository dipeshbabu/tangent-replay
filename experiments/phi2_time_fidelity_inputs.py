"""Assign fresh within-template Phi-2 time–fidelity prompts without model queries."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from experiments.phi2_budget_inputs import signature
from experiments.pythia_compiler_study.inputs import seed_for, task_pool, tokenize_record


def prepare(tokenizer_path, prior_paths, pilot_path):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    seen = set()
    for path in prior_paths:
        prior = json.loads(path.read_text())
        stages = prior["tasks"].values() if "tasks" in prior else (prior["groups"],)
        for task in stages:
            for groups in task.values():
                for group in groups:
                    for record in group["discovery"] + group["heldout"]:
                        seen.update(signature(record, key) for key in ("input_ids", "donor_input_ids"))

    raw_records, source = task_pool("ioi", "test")
    underlying = json.loads(source.read_bytes())
    templates = defaultdict(list)
    for raw in raw_records:
        record, _ = tokenize_record(raw, {"phi-2": tokenizer})
        if record is not None:
            templates[underlying[record["source_row"]]["template"]].append(record)
    groups = []
    for template in sorted(templates, key=lambda text: seed_for("phi2-curve-template-v1", text)):
        fresh = []
        for record in sorted(templates[template],
                             key=lambda row: seed_for("phi2-curve-prompts-v1", row["identity"])):
            tokens = {signature(record, key) for key in ("input_ids", "donor_input_ids")}
            if seen.isdisjoint(tokens):
                fresh.append(record)
                seen.update(tokens)
            if len(fresh) == 8:
                break
        if len(fresh) != 8:
            raise ValueError("A test template lacks eight unused, token-aligned prompt pairs.")
        groups.append({"group": len(groups), "template": template, "discovery": fresh[:2], "heldout": fresh[2:]})
    if len(groups) != 9:
        raise ValueError("The protocol requires all nine MIB IOI test templates.")
    prior_pilot = json.loads(pilot_path.read_text())["groups"]["development"][0]
    return {
        "task": "MIB IOI", "model": "microsoft/phi-2",
        "revision": "810d367871c1d460086d9f82db8696f2e0a0fcd0",
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "test_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "excluded_input_artifacts": [hashlib.sha256(p.read_bytes()).hexdigest() for p in prior_paths],
        "selection_uses_model_outputs": False, "pilot": prior_pilot, "groups": groups,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot-from", type=Path, required=True)
    p.add_argument("--exclude", type=Path, nargs="+", required=True)
    args = p.parse_args()
    assignment = prepare(args.tokenizer, args.exclude, args.pilot_from)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(assignment, out, sort_keys=True, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
