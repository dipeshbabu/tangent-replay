"""Freeze unseen IOI templates and a shared held-out-aligned selection rule."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.phi2_color_target_protocol import load_prior
from experiments.phi2_fidelity_superiority_protocol import prior_signatures, signatures
from experiments.pythia_compiler_study.inputs import digest, seed_for, task_pool, tokenize_record

DEADLINE = 90
SEARCH_DEADLINE = 60
CAP = 8192
DENSITY = .20
PROFILES = [["nnsight_graph", 1], ["packed_graph", 128]]
SHORTLIST = 16
DISCOVERY = 2
SELECTION = 4
HELDOUT = 12
TEMPLATES = 10
GROUPS_PER_TEMPLATE = 2
BOOTSTRAP_SEED = 630124


def earlier_templates(value, by_text):
    if isinstance(value, dict):
        if value.get("task") == "ioi" and "text" in value:
            yield by_text[value["text"]]
        if "template" in value and isinstance(value["template"], str):
            yield value["template"]
        for item in value.values():
            yield from earlier_templates(item, by_text)
    elif isinstance(value, list):
        for item in value:
            yield from earlier_templates(item, by_text)


def prepare(tokenizer_path, earlier, pilot_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    partitions, by_text = {}, {}
    for name in ("train", "validation", "test"):
        pool, path = task_pool("ioi", name)
        raw = json.loads(path.read_bytes())
        partitions[name] = (pool, path, raw)
        by_text.update({row["prompt"]: row["template"] for row in raw})
    used, seen = set(), set()
    for path in earlier:
        prior = load_prior(path)
        used.update(earlier_templates(prior, by_text))
        seen.update(prior_signatures(prior))
    pilot = dict(load_prior(pilot_path)["pilot"])
    pilot["selection"] = pilot["heldout"][:SELECTION]
    pilot["heldout"] = pilot["heldout"][SELECTION:]
    assert pilot["template"] in used and len(pilot["selection"]) == SELECTION
    seen.update(prior_signatures(pilot))
    candidates = defaultdict(list)
    for pool, _, raw in partitions.values():
        for row in pool:
            key = raw[row["source_row"]]["template"]
            if key not in used:
                candidates[key].append(row)
    assert len(candidates) == TEMPLATES
    order = sorted(candidates, key=lambda key: seed_for("phi2-rerank-template-v1", key))
    indexed = {}
    size = DISCOVERY + SELECTION + HELDOUT
    for key in order:
        found = []
        for row in sorted(candidates[key], key=lambda item: seed_for("phi2-rerank-input-v1", item["identity"])):
            data, _ = tokenize_record(row, {"phi-2": tokenizer})
            if data and seen.isdisjoint(signatures(data)):
                found.append(data)
                seen.update(signatures(data))
            if len(found) == size * GROUPS_PER_TEMPLATE:
                break
        assert len(found) == size * GROUPS_PER_TEMPLATE
        indexed[key] = [found[i:i + size] for i in range(0, len(found), size)]
    groups = []
    for replica in range(GROUPS_PER_TEMPLATE):
        for index, key in enumerate(order):
            rows = indexed[key][replica]
            groups.append({"group": len(groups), "replica": replica, "template": key,
                           "first_arm": (index + replica) % 2, "discovery": rows[:DISCOVERY],
                           "selection": rows[DISCOVERY:DISCOVERY + SELECTION],
                           "heldout": rows[DISCOVERY + SELECTION:]})
    return {
        "model": "microsoft/phi-2", "revision": "810d367871c1d460086d9f82db8696f2e0a0fcd0",
        "tokenizer_sha256": digest(tokenizer_path),
        "source_hashes": {name: digest(path) for name, (_, path, _) in partitions.items()},
        "prior_assignments": {path.as_posix(): digest(path) for path in earlier},
        "prior_templates": sorted(used), "pilot_input_sha256": digest(pilot_path),
        "pilot": pilot, "groups": groups, "assignment_uses_model_outputs": False,
    }


def discovery_losses(values, targets):
    return np.square(values.astype(np.float64) - targets[:, None]).mean(axis=0)


def shortlist(loss):
    if loss.ndim != 1 or len(loss) < SHORTLIST or not np.isfinite(loss).all():
        raise ValueError("The shortlist requires enough finite discovery scores.")
    return np.argsort(loss, kind="stable")[:SHORTLIST]


def choose(candidates, loss, logits, full):
    if (logits.shape != (SELECTION, SHORTLIST, full.shape[-1])
            or full.ndim != 2 or len(full) != SELECTION
            or not np.isfinite(logits).all() or not np.isfinite(full).all()):
        raise ValueError("Unexpected or nonfinite selection logits.")
    labels = full.argmax(axis=1)
    hits = (logits.argmax(axis=2) == labels[:, None]).sum(axis=0)
    values = logits.astype(np.float64)
    maximum = values.max(axis=-1, keepdims=True)
    centered = values - maximum
    log_den = np.log(np.exp(centered).sum(axis=-1))
    log_p = np.take_along_axis(centered, np.broadcast_to(labels[:, None, None], (SELECTION, SHORTLIST, 1)),
                              axis=-1)[..., 0] - log_den
    winner = np.lexsort((candidates, loss[candidates], -log_p.mean(axis=0), -hits))[0]
    return int(candidates[winner])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("earlier", type=Path, nargs="+")
    args = parser.parse_args()
    result = prepare(args.tokenizer, args.earlier, args.pilot)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
