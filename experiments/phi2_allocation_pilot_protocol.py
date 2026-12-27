"""Assign training prompts and define how the pilot splits a search budget.

The pilot asks whether a fixed search budget is better spent on more masks or on
more discovery prompts. It is exploratory. Any confirmation needs fresh prompts,
which must exclude this assignment.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.phi2_color_target_protocol import load_prior
from experiments.phi2_fidelity_superiority_protocol import prior_signatures, signatures
from experiments.pythia_compiler_study.inputs import digest, seed_for, task_pool, tokenize_record

DENSITY = 0.20
DEADLINE = 90.0
RESERVE = 8.0  # Matches the validation reserve in phi2_budget_study.
TEMPLATES = 10
GROUPS_PER_TEMPLATE = 2
DISCOVERY = 8
HELDOUT = 32
CHUNK = 128
# Masks scored for a split that uses this many discovery prompts. Splits are
# nested, so prompt i needs scores only for the splits that include it. The caps
# leave room above the roughly 3,000 two-prompt masks Replay should afford. A cap
# that binds would hold back one split and bias the comparison.
CAPS = {1: 4096, 2: 4096, 4: 2048, 8: 1024}
RANKINGS = (2, 8)  # Discovery prompts used to rank components.
GRID = (1, 32, 64, 128, 256, 512, 1024, 2048, 4096)
ARMS = ("nnsight", "replay")
STEP = 32
BATCHES = (8, 32, 128)  # Batched NNsight sizes. Each must divide CHUNK.
BATCH_PROMPTS = 2
BATCH_MASKS = 1024
SKIP_DENSITIES = (0.10, 0.20)  # The two densities reported in the paper.


def masks_needed(prompt):
    """Return how many masks discovery prompt ``prompt`` (from zero) must score."""
    return max(cap for prompts, cap in CAPS.items() if prompts > prompt)


def affordable(prompts, rank_seconds, setup_seconds, mask_seconds):
    """Return the masks that fit the deadline, and whether the scored cap bound it.

    Every prompt pays its own setup. More prompts therefore cost more than a
    proportional cut in masks.
    """
    remaining = DEADLINE - RESERVE - rank_seconds - prompts * setup_seconds
    count = int(max(0.0, remaining) / (prompts * mask_seconds)) // STEP * STEP
    return min(count, CAPS[prompts]), count > CAPS[prompts]


def choose(values, targets, prompts, count):
    """Return the mask with the lowest mean squared contrast error.

    ``values`` is prompts by masks, padded with NaN where nothing was scored.
    Ties go to the lowest index, as in the timed searches.
    """
    block = np.asarray(values, dtype=np.float64)[:prompts, :count]
    if block.shape != (prompts, count) or not count or not np.isfinite(block).all():
        raise ValueError("The split needs a finite score for every mask and prompt.")
    return int(np.square(block - np.asarray(targets)[:prompts, None]).mean(axis=0).argmin())


def attention_skipped(masks, heads):
    """Return the share of attention calls whose mask keeps no head in that layer."""
    kept = np.asarray(masks, dtype=bool).reshape(len(masks), -1, heads + 1)[:, :, :heads].any(axis=2)
    return float(1 - kept.mean())


def compare_batched(batched, exact, targets):
    """Report whether batched scores would lead to the same circuit as exact scores.

    ``exact_winner_rank`` is where batched scoring places the exact winner, from
    zero. A small rank means rescoring a short list would recover the winner.
    """
    prompts, count = batched.shape
    winner = choose(exact, targets, prompts, count)
    loss = np.square(batched.astype(np.float64) - np.asarray(targets)[:prompts, None]).mean(axis=0)
    return {"max_error": float(np.abs(batched.astype(np.float64) - exact[:prompts, :count]).max()),
            "same_choice": choose(batched, targets, prompts, count) == winner,
            "exact_winner_rank": int(np.flatnonzero(np.argsort(loss, kind="stable") == winner)[0])}


def prepare(tokenizer_path, prior_paths=()):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    seen = set()
    for path in prior_paths:
        seen.update(prior_signatures(load_prior(path)))
    pool, source = task_pool("ioi", "train")
    raw = json.loads(source.read_bytes())
    buckets = defaultdict(list)
    for row in pool:
        buckets[raw[row["source_row"]]["template"]].append(row)
    if len(buckets) != TEMPLATES:
        raise ValueError(f"Expected {TEMPLATES} training templates, found {len(buckets)}.")
    indexed = {}
    size = DISCOVERY + HELDOUT
    for template in sorted(buckets, key=lambda key: seed_for("phi2-allocation-template-v1", key)):
        chosen = []
        for row in sorted(buckets[template], key=lambda r: seed_for("phi2-allocation-input-v1", r["identity"])):
            record, _ = tokenize_record(row, {"phi-2": tokenizer})
            if record is None or not seen.isdisjoint(signatures(record)):
                continue
            chosen.append(record)
            seen.update(signatures(record))
            if len(chosen) == GROUPS_PER_TEMPLATE * size:
                break
        if len(chosen) != GROUPS_PER_TEMPLATE * size:
            raise ValueError(f"Insufficient unused records for template {template!r}.")
        indexed[template] = [chosen[i:i + size] for i in range(0, len(chosen), size)]
    # The first pass covers every template once, so a shorter run stays balanced.
    groups = []
    for replica in range(GROUPS_PER_TEMPLATE):
        for template, rows in indexed.items():
            groups.append({"group": len(groups), "template": template, "replica": replica,
                           "discovery": rows[replica][:DISCOVERY], "heldout": rows[replica][DISCOVERY:]})
    return {
        "model": "microsoft/phi-2", "revision": "810d367871c1d460086d9f82db8696f2e0a0fcd0",
        "task": "MIB IOI", "split": "train", "purpose": "exploratory pilot",
        "tokenizer_sha256": digest(tokenizer_path), "source_sha256": digest(source),
        "prior_assignments": {path.as_posix(): digest(path) for path in prior_paths},
        "assignment_uses_model_outputs": False, "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="Earlier assignments whose prompts to skip.")
    args = parser.parse_args()
    assignment = prepare(args.tokenizer, args.exclude)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(assignment, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
