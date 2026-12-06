"""Input assignment and deterministic search for the Phi-2 color study."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.pythia_compiler_study.inputs import (
    digest, make_bank, seed_for, task_pool, tokenize_record,
)

REVISION = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
DEADLINE = 90.0
RESERVE = 8.0
CHUNK = 128
ROUNDS = 32
DENSITY = 0.20
TARGET = 0.80
MARGIN = 0.10
PROMPTS = {"discovery": 2, "validation": 5, "test": 5}
GROUP_COUNTS = {"development": 2, "confirmation": 10}


def load_prior(path):
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            return json.loads(archive.read("inputs.json"))
    return json.loads(path.read_bytes())


def identities(record):
    return {("concept", record["cluster"]),
            ("ids", tuple(record["input_ids"])),
            ("ids", tuple(record["donor_input_ids"]))}


def prepare(tokenizer_path, prior_paths):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    used = set()
    for path in prior_paths:
        for groups in load_prior(path)["tasks"]["colors"].values():
            for group in groups:
                for record in group["discovery"] + group["heldout"]:
                    used.update(identities(record))
    sources, pools = {}, {}
    for split in ("train", "validation", "test"):
        pool, path = task_pool("colors", split)
        sources[split] = digest(path)
        pools[split] = sorted(pool, key=lambda row: seed_for(
            "phi-color-target-v1", split, row["identity"]))

    def choose(splits, count):
        rows = []
        for split in splits:
            for source in pools[split]:
                row, _ = tokenize_record(source, {"phi": tokenizer})
                if row is None or not used.isdisjoint(identities(row)):
                    continue
                used.update(identities(row))
                rows.append(row)
                if len(rows) == count:
                    return rows
        raise ValueError(f"Only {len(rows)} of {count} fresh eligible rows across {splits}")

    assignments = {"development": [], "confirmation": []}
    for phase, count in GROUP_COUNTS.items():
        for index in range(count):
            final_splits = ("train",) if phase == "development" else ("test", "validation")
            assignments[phase].append({
                "group": index, "discovery": choose(("train",), PROMPTS["discovery"]),
                "validation": choose(("train",), PROMPTS["validation"]),
                "test": choose(final_splits, PROMPTS["test"]),
            })
    return {
        "model": "microsoft/phi-2", "revision": REVISION, "dataset": "MIB CopyColors MCQA (four choices)",
        "tokenizer_sha256": digest(tokenizer_path), "source_sha256": sources,
        "prior_assignment_sha256": [digest(p) for p in prior_paths],
        "groups": assignments, "selection_uses_model_outputs": False,
    }


def neighborhood(center, round_number, seed, seen):
    """Generate a seeded sample of previously unseen single-swap neighbors."""
    rng = np.random.default_rng(seed_for("phi-color-target-swap", seed, round_number))
    retained, removed = np.flatnonzero(center), np.flatnonzero(~center)
    if not len(retained) or not len(removed):
        raise ValueError("Single swaps require retained and removed nodes")
    rows = []
    # Bound generation even if the small-model test fixture exhausts its neighbors.
    for _ in range(CHUNK * 32):
        row = center.copy()
        row[rng.choice(retained)] = False
        row[rng.choice(removed)] = True
        key = np.packbits(row).tobytes()
        if key not in seen:
            seen.add(key)
            rows.append(row)
            if len(rows) == CHUNK:
                break
    return np.asarray(rows, dtype=bool).reshape(-1, len(center))


def initial_bank(ranks, seed):
    return make_bank(len(ranks), DENSITY, CHUNK, seed, ranks)


def threshold(count):
    return math.ceil(TARGET * count)


def validation_round(number):
    return number == 1 or number % 4 == 0


def audit_predictions(circuit, full, labels):
    if (circuit.shape != full.shape or circuit.ndim != 2 or
            len(circuit) != len(labels) or not np.isfinite(circuit).all() or not np.isfinite(full).all()):
        raise ValueError("Invalid vocabulary logits")
    prediction, expected = circuit.argmax(axis=1), full.argmax(axis=1)
    return {"n": len(full), "agreement": int(np.sum(prediction == expected)),
            "accuracy": int(np.sum(prediction == labels)), "full_accuracy": int(np.sum(expected == labels))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("prior", type=Path, nargs="+")
    args = parser.parse_args()
    assignment = prepare(args.tokenizer, args.prior)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(assignment, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
