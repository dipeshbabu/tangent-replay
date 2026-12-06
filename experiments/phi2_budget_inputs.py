"""Assign disjoint, token-aligned IOI groups before any Phi-2 evaluation."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from experiments.pythia_compiler_study.inputs import seed_for, task_pool, tokenize_record


def signature(record, key):
    return tuple(record[key])


def prepare(tokenizer_path, prior_input_paths):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    seen = set()
    for path in prior_input_paths:
        previous = json.loads(path.read_text())
        for stages in previous["tasks"].values():
            for groups in stages.values():
                for group in groups:
                    for record in group["discovery"] + group["heldout"]:
                        seen.update(signature(record, key) for key in ("input_ids", "donor_input_ids"))

    assignment, sources = {}, {}
    for phase, split, template_count, per_template in (
        ("development", "validation", 4, 1), ("confirmation", "test", 9, 2)
    ):
        pool, path = task_pool("ioi", split)
        raw = json.loads(path.read_bytes())
        sources[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        templates = defaultdict(list)
        for item in pool:
            record, _ = tokenize_record(item, {"phi-2": tokenizer})
            if record is not None:
                templates[raw[record["source_row"]]["template"]].append(record)
        groups = []
        for template in sorted(templates, key=lambda t: seed_for("phi2-budget-templates-v1", phase, t)):
            chosen, new_signatures = [], set()
            for record in sorted(templates[template],
                                 key=lambda r: seed_for("phi2-budget-records-v1", phase, r["identity"])):
                tokens = {signature(record, key) for key in ("input_ids", "donor_input_ids")}
                if (seen | new_signatures).isdisjoint(tokens):
                    chosen.append(record)
                    new_signatures.update(tokens)
                if len(chosen) == per_template * 8:
                    break
            if len(chosen) != per_template * 8:
                continue
            seen.update(new_signatures)
            for i in range(per_template):
                rows = chosen[i * 8:(i + 1) * 8]
                groups.append({"group": len(groups), "template": template,
                               "discovery": rows[:2], "heldout": rows[2:]})
            if len(groups) == template_count * per_template:
                break
        if len(groups) != template_count * per_template:
            raise ValueError(f"Insufficient fresh, disjoint IOI records for {phase}.")
        assignment[phase] = groups
    return {
        "task": "MIB IOI", "model": "microsoft/phi-2",
        "revision": "810d367871c1d460086d9f82db8696f2e0a0fcd0",
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "source_sha256": sources,
        "prior_assignments_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in prior_input_paths],
        "selection_uses_model_outputs": False, "groups": assignment,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("prior_assignments", type=Path, nargs="+")
    args = parser.parse_args()
    result = prepare(args.tokenizer, args.prior_assignments)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
