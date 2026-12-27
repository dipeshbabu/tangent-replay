"""Freeze ARC token sequences and clocks without running the model."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

REVISION = "ab946b6cf3e2543e590adbeebd531c52b8eb4ff8"
MODEL_REVISION = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
TOKENIZER_SHA256 = "337da36be7a71a6e88aa9148967a7bc8736f4b47c7de8e19ba92b89e80734cfc"
SPLIT_SHA256 = {
    "train": "4d7e536dc605c0574ead412827a649103bc8d21257b23cb16cfe7d56361ada7b",
    "validation": "534d60e3b53f6b2b05fdad917204315a290da1749e8d40682a5ffb19704b871c",
    "test": "48429976011f4c3c7144b7d3e004d61fb18ff7102f327c27574060aa93359baa",
}
LABELS = "ABCD"
BINS = {"short": (1, 63), "long": (64, 188)}
GROUPS_PER_BIN = 10
STUDY_SETTINGS = {
    "resident_request_deadline_seconds": 90,
    "candidate_search_deadline_seconds": 60,
    "retained_fraction": 0.20,
    "candidate_cap": 8192,
    "chunk_size": 128,
    "shortlist": 16,
    "profiles": [["nnsight_graph", 1], ["packed_graph", 128]],
    "discovery_per_group": 2,
    "selection_per_group": 4,
    "heldout_per_group": 12,
    "absolute_contrast_tolerance": 0.0001,
    "scaled_vector_tolerance": 0.0001,
    "allocator_restoration_bytes": 16 * 1024**2,
    "worker_limit_seconds": 145 * 60,
}


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def stable_order(row, split):
    return sha256(f"phi2-arc-fidelity-v1/{split}/{row['arc_id']}".encode()).digest(), row["arc_id"]


def disjoint_keys(record):
    return (
        ("question", record["question_key"]),
        ("arc_id", record["arc_id"]),
        ("tokens", tuple(record["input_ids"])),
        ("tokens", tuple(record["donor_input_ids"])),
    )


def encode_pair(row, split, tokenizer):
    recipient = row["prompt"]
    alternative = row["answerPosition_counterfactual"]
    donor = alternative["prompt"]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    clean_ids, donor_ids = encode(recipient), encode(donor)
    if len(clean_ids) != len(donor_ids) or clean_ids == donor_ids:
        return None
    mode = next((name for name, (start, end) in BINS.items() if start <= len(clean_ids) <= end), None)
    if (
        mode is None
        or row["label"] not in LABELS
        or alternative["label"] not in LABELS
        or row["label"] == alternative["label"]
    ):
        return None
    output_labels = []
    for label in LABELS:
        clean_completion, donor_completion = encode(recipient + " " + label), encode(donor + " " + label)
        if (
            clean_completion[:-1] != clean_ids
            or donor_completion[:-1] != donor_ids
            or clean_completion[-1] != donor_completion[-1]
        ):
            return None
        output_labels.append(clean_completion[-1])
    if len(set(output_labels)) != 4:
        return None
    first_difference = next(
        index for index, (left, right) in enumerate(zip(clean_ids, donor_ids)) if left != right
    )
    return {
        "arc_id": row["arc_id"],
        "question_key": " ".join(row["question"].casefold().split()),
        "source_split": split,
        "input_ids": clean_ids,
        "donor_input_ids": donor_ids,
        "labels": [
            output_labels[LABELS.index(row["label"])],
            output_labels[LABELS.index(alternative["label"])],
        ],
        "choices": output_labels,
        "answer": row["label"],
        "stratum": mode,
        "sequence_length": len(clean_ids),
        "first_difference": first_difference,
    }


def select(pools, stratum, labels, seen):
    found = []
    for label in labels:
        queue = pools[stratum, label]
        while queue:
            candidate = queue.pop()
            keys = disjoint_keys(candidate)
            if seen.isdisjoint(keys):
                seen.update(keys)
                found.append(candidate)
                break
        else:
            raise ValueError(f"Insufficient disjoint ARC inputs in {stratum} for label {label}.")
    return found


def read_split(split, data_dir):
    url = f"https://huggingface.co/datasets/mib-bench/arc_challenge/resolve/{REVISION}/{split}.jsonl"
    if data_dir is None:
        with urlopen(url, timeout=45) as response:
            raw = response.read()
    else:
        raw = (data_dir / f"{split}.jsonl").read_bytes()
    if sha256(raw).hexdigest() != SPLIT_SHA256[split]:
        raise ValueError(f"Unexpected ARC {split} split. Use the pinned revision {REVISION}.")
    return url, [json.loads(line) for line in raw.splitlines() if line]


def development_sample(records, tokenizer, url):
    """The feasibility screen sampled 24 questions per answer before any model calls."""
    by_label = defaultdict(list)
    for row in records:
        by_label[row["label"]].append(row)
    rows = []

    def order(row):
        return sha256(("tangent-replay-arc-dev-v1/" + row["arc_id"]).encode()).digest()

    for label in LABELS:
        for row in sorted(by_label[label], key=order)[:24]:
            pair = encode_pair(row, "train", tokenizer)
            if pair is None:
                raise ValueError("An ARC training question fails the alignment check.")
            recipient = {
                "input_ids": pair["input_ids"],
                "label_ids": pair["choices"],
                "target": LABELS.index(label),
            }
            donor = {
                "input_ids": pair["donor_input_ids"],
                "label_ids": pair["choices"],
                "target": LABELS.index(row["answerPosition_counterfactual"]["label"]),
            }
            rows.append({"arc_id": row["arc_id"], "recipient": recipient, "donor": donor})
    if len(rows) != 96 or len({row["arc_id"] for row in rows}) != 96:
        raise ValueError("Expected 96 distinct training pairs.")
    return {
        "source": url,
        "source_sha256": SPLIT_SHA256["train"],
        "model_revision": MODEL_REVISION,
        "status": "development only. No circuit masks or held-out prompts queried.",
        "criterion": "At least 60 of 96 pairs must choose both expected answer labels among four choices. Score all pairs and preserve all outputs.",
        "minimum_correct_pairs": 60,
        "rows": rows,
    }


def prepare(tokenizer_path, data_dir=None):
    if checksum(tokenizer_path) != TOKENIZER_SHA256:
        raise ValueError("Expected the Phi-2 tokenizer from the registered revision.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    train_url, train_rows = read_split("train", data_dir)
    prior = development_sample(train_rows, tokenizer, train_url)
    tested = {row["arc_id"] for row in prior["rows"]}
    metadata, datasets, seen = {}, {}, set()
    for split in ("validation", "test", "train"):
        url, records = (train_url, train_rows) if split == "train" else read_split(split, data_dir)
        pools = defaultdict(list)
        for row in sorted(records, key=lambda row: stable_order(row, split), reverse=True):
            if row["arc_id"] in tested:
                continue
            record = encode_pair(row, split, tokenizer)
            if record:
                pools[record["stratum"], record["answer"]].append(record)
        metadata[split] = {
            "url": url,
            "sha256": SPLIT_SHA256[split],
            "rows": len(records),
            "eligible": {f"{s}/{l}": len(pools[s, l]) for s in BINS for l in LABELS},
        }
        datasets[split] = pools

    groups, pilots = [], []
    for index in range(GROUPS_PER_BIN):
        for stratum in BINS:
            i = len(groups)
            discovery_labels = LABELS[index % 4] + LABELS[(index + 1) % 4]
            groups.append(
                {
                    "group": i,
                    "template": f"arc-workflow-{i:02d}",
                    "stratum": stratum,
                    "first_arm": (index + list(BINS).index(stratum)) % 2,
                    "discovery": select(datasets["validation"], stratum, discovery_labels, seen),
                    "selection": select(datasets["validation"], stratum, LABELS, seen),
                    "heldout": select(datasets["test"], stratum, LABELS * 3, seen),
                }
            )
    for i, stratum in enumerate(BINS):
        train = datasets["train"]
        pilots.append(
            {
                "group": i,
                "template": f"arc-train-pilot-{i:02d}",
                "stratum": stratum,
                "first_arm": i,
                "discovery": select(train, stratum, "AC", seen),
                "selection": select(train, stratum, LABELS, seen),
                "heldout": select(train, stratum, LABELS * 3, seen),
            }
        )
    result = {
        "schema": "phi2_arc_fidelity_v1",
        "source_revision": REVISION,
        "model": "microsoft/phi-2",
        "model_revision": MODEL_REVISION,
        "tokenizer_sha256": checksum(tokenizer_path),
        "source_metadata": metadata,
        "strata_inclusive_token_lengths": {k: list(v) for k, v in BINS.items()},
        "groups": groups,
        "pilots": pilots,
        "prior_queries_excluded": sorted(tested),
        "assignment_uses_model_outputs": False,
        "settings": STUDY_SETTINGS,
        "inference": {
            "unit": "paired workflow within input-token-length stratum",
            "bootstrap_draws": 50_000,
            "bootstrap_seed": 64499094,
            "primary": "Replay minus NNsight full-vocabulary fidelity",
            "superiority_rule": "one-sided 95% lower bound strictly above zero",
            "secondary_joint": "count ratio lower bound above one, Replay fidelity at least 80%, fidelity lower bound at least -10 percentage points",
            "missing_or_unqualified": "report coverage, individual failures and all costs without aggregate performance inference",
            "additional_metrics": [
                "task accuracy from full vocabulary",
                "forced-choice accuracy",
                "matched selected masks",
                "audit seconds",
            ],
        },
    }
    return prior, result


def validate_assignment(assignment):
    seen_questions, seen_ids, seen_tokens = set(), set(), set()
    assert len(set(assignment["prior_queries_excluded"])) == 96
    assert Counter(g["stratum"] for g in assignment["pilots"]) == {"long": 1, "short": 1}
    if (
        assignment.get("schema") != "phi2_arc_fidelity_v1"
        or assignment["model_revision"] != MODEL_REVISION
        or assignment["source_revision"] != REVISION
        or assignment["settings"] != STUDY_SETTINGS
        or assignment["tokenizer_sha256"] != TOKENIZER_SHA256
        or len(assignment["pilots"]) != 2
        or assignment["strata_inclusive_token_lengths"]
        != {key: list(limits) for key, limits in BINS.items()}
        or assignment["inference"]["bootstrap_seed"] != 64499094
        or assignment["inference"]["bootstrap_draws"] != 50_000
    ):
        raise ValueError("Unexpected ARC design or runtime settings.")
    assert assignment["assignment_uses_model_outputs"] is False
    assert Counter(g["stratum"] for g in assignment["groups"]) == {"long": 10, "short": 10}
    assert Counter((g["stratum"], g["first_arm"]) for g in assignment["groups"]) == {
        (stratum, arm): 5 for stratum in ("long", "short") for arm in (0, 1)
    }
    for part in ("pilots", "groups"):
        assert [g["group"] for g in assignment[part]] == list(range(len(assignment[part])))
        for group in assignment[part]:
            for role, size in (("discovery", 2), ("selection", 4), ("heldout", 12)):
                assert len(group[role]) == size
                for record in group[role]:
                    expected_split = (
                        "train" if part == "pilots" else "test" if role == "heldout" else "validation"
                    )
                    assert record["source_split"] == expected_split
                    assert (
                        record["arc_id"] not in seen_ids
                        and record["arc_id"] not in assignment["prior_queries_excluded"]
                    )
                    assert record["question_key"] not in seen_questions
                    seen_ids.add(record["arc_id"])
                    seen_questions.add(record["question_key"])
                    pair = {tuple(record["input_ids"]), tuple(record["donor_input_ids"])}
                    assert len(pair) == 2 and seen_tokens.isdisjoint(pair)
                    seen_tokens.update(pair)
                    low, high = assignment["strata_inclusive_token_lengths"][group["stratum"]]
                    assert all(low <= len(sequence) <= high for sequence in pair)
                    assert len(set(record["choices"])) == 4 and len(set(record["labels"])) == 2
                    assert all(label in record["choices"] for label in record["labels"])
                    assert record["stratum"] == group["stratum"] and len({len(seq) for seq in pair}) == 1
                    assert record["sequence_length"] == len(record["input_ids"])
                    first = next(
                        i
                        for i, (x, y) in enumerate(zip(record["input_ids"], record["donor_input_ids"]))
                        if x != y
                    )
                    assert first == record["first_difference"]
                    assert record["choices"][LABELS.index(record["answer"])] == record["labels"][0]
    return {"independent_question_pairs": len(seen_ids), "unique_token_sequences": len(seen_tokens)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Phi-2 tokenizer.json")
    parser.add_argument(
        "--data-dir", type=Path, help="Optional local copy of the three pinned ARC JSONL splits"
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two assignments")
    args = parser.parse_args()
    development, assignment = prepare(args.tokenizer, args.data_dir)
    validate_assignment(assignment)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in (("development.json", development), ("assignment.json", assignment)):
        path = args.output / name
        # Preserve the registered file digests across operating systems.
        with path.open("x", encoding="utf-8", newline="\r\n") as stream:
            json.dump(data, stream, indent=2, sort_keys=name == "assignment.json")
            stream.write("\n")
        print(checksum(path), name)


if __name__ == "__main__":
    main()
