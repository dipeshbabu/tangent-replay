"""Fresh assignments and paired contrasts for held-out counterfactual interventions."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
DATA = ROOT / "artifacts/components"
PREV = ROOT / "artifacts/ranking"
MODELS = ["Qwen3-1.7B-Base", "SmolLM2-1.7B"]
LETTERS = "ABCD"
N = 24


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sequence_set(r):
    if isinstance(r, dict):
        for k, v in r.items():
            if k in ("x", "d", "input_ids", "donor_input_ids", "other") and isinstance(
                v, list
            ):
                yield tuple(v)
            else:
                yield from sequence_set(v)
    elif isinstance(r, list):
        for row in r:
            yield from sequence_set(row)


def main():
    read = lambda f: json.loads(f.read_bytes())

    def key(s):
        return hashlib.sha256(("mechanisms-v1/" + s).encode()).digest()

    tokens = {}
    used = {}
    md = {}
    for m in MODELS:
        t = ROOT / "artifacts/tokenizers" / m / "tokenizer.json"
        old = read(ROOT / "benchmarks/transfer/assignments" / (m + ".json"))
        assert sha(t) == old["tokenizer_digest"]
        tokens[m] = Tokenizer.from_file(str(t))
        used[m] = set(sequence_set(old))
        md[m] = sha(t)
    meta = read(ROOT / "artifacts/phi2_arc_fidelity_v1/assignment.json")
    seen = set(meta["prior_queries_excluded"])
    questions = set()
    for g in meta["pilots"] + meta["groups"]:
        for label in ("discovery", "selection", "heldout"):
            for q in g[label]:
                seen.add(q["arc_id"])
                questions.add(q["question_key"])
    prev = read(
        ROOT / "benchmarks/ranking/assignments/Qwen3-1.7B-Base.json"
    )
    used[MODELS[0]].update(sequence_set(prev))
    seen.update(
        row["id"]
        for g in prev
        if g["task"] == "arc"
        for row in g["discovery"] + g["test"]
    )
    data = {}
    for split in ("train", "validation", "test"):
        f = (DATA if split == "validation" else PREV) / (split + ".jsonl")
        assert sha(f) == meta["source_metadata"][split]["sha256"]
        data[split] = [json.loads(x) for x in f.read_bytes().splitlines()]
        md[split] = sha(f)
        for q in data[split]:
            if q["arc_id"] in seen:
                questions.add(" ".join(q["question"].casefold().split()))

    def encode(x, d, a, b, idx):
        record = {}
        for m, t in tokens.items():
            enc = lambda s, t=t: t.encode(s, add_special_tokens=False).ids
            left, right = enc(x), enc(d)
            if len(left) != len(right) or left == right or len(left) > 128:
                return
            if any(tuple(v) in used[m] for v in (left, right)):
                return
            y, z = enc(" " + a), enc(" " + b)
            if len(y) != 1 or len(z) != 1 or y == z:
                return
            if any(
                enc(string + " " + v) != s + label
                for s, string in ((left, x), (right, d))
                for v, label in [(a, y), (b, z)]
            ):
                return
            record[m] = {"id": idx, "x": left, "d": right, "a": y[0], "b": z[0]}
        for m, r in record.items():
            used[m].update((tuple(r["x"]), tuple(r["d"])))
        return record

    pools = defaultdict(list)
    for split in ("train", "test", "validation"):
        for q in sorted(data[split], key=lambda x: key(x["arc_id"])):
            qkey = " ".join(q["question"].casefold().split())
            if q["arc_id"] in seen or qkey in questions:
                continue
            d = q["answerPosition_counterfactual"]
            if set(q["choices"]["label"]) != set(LETTERS) or d["label"] not in LETTERS:
                continue
            r = encode(
                q["prompt"],
                d["prompt"],
                q["label"],
                d["label"],
                split + "/" + q["arc_id"],
            )
            if not r:
                continue
            pool = "train" if split == "train" else "evaluation"
            pools[pool, q["label"]].append(r)
            seen.add(q["arc_id"])
            questions.add(qkey)
    print({str(k): len(v) for k, v in pools.items()})
    out = {m: [] for m in MODELS}

    def add(i, task, discovery, test):
        for m in MODELS:
            out[m].append(
                {
                    "id": f"{task}-{i:02}",
                    "task": task,
                    "dev": i < 2,
                    "discovery": [x[m] for x in discovery],
                    "test": [x[m] for x in test],
                }
            )

    for i in range(N + 2):
        disc = [pools["train", LETTERS[(i + j) % 4]].pop() for j in (0, 2)]
        hold = [
            pools["train" if i < 2 else "evaluation", letter].pop()
            for letter in LETTERS
        ]
        add(i, "arc", disc, hold)
    # Original agreement probes use the noun contrasts, not BLiMP's sentences or task metric.
    path = DATA / "regular_plural_subject_verb_agreement_2.jsonl"
    md["blimp_noun_source"] = sha(path)
    pairs = set()
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        a, b = sorted(
            (row["two_prefix_prefix_good"], row["two_prefix_prefix_bad"]), key=len
        )
        if not (b in (a + "s", a + "es") or (a, b) == ("The child", "The children")):
            continue
        if a in (
            "The committee",
            "The association",
            "The family",
            "The couple",
            "The company",
            "The staff",
            "The team",
        ):
            continue
        pairs.add((a, b))
    phrases = [
        "near the window",
        "beside the gates",
        "behind the curtain",
        "by the shelves",
        "next to the tree",
        "above the boxes",
    ]
    eligible = []
    for singular, plural in sorted(pairs, key=lambda pair: key(pair[0])):
        strings = [" " + s for s in (singular, plural)]
        if all(
            len(t.encode(strings[0], add_special_tokens=False).ids)
            == len(t.encode(strings[1], add_special_tokens=False).ids)
            for t in tokens.values()
        ):
            eligible.append((singular, plural))
    print("eligible noun pairs", len(eligible))
    assert len(eligible) >= 2 * (N + 2)
    for i in range(N + 2):

        def example(j, i=i):
            sg, pl = eligible[2 * i + int(j >= 2)]
            swap = (i + j // 2 + j) % 2
            x, d = (sg, pl) if not swap else (pl, sg)
            a, b = ("is", "are") if not swap else ("are", "is")
            lead = (
                "Complete with is or are. "
                if (i // 2 + j // 2) % 2 == 0
                else "Complete with are or is. "
            )
            result = encode(
                lead + x + " " + phrases[j],
                lead + d + " " + phrases[j],
                a,
                b,
                f"agr/{i}/{j}",
            )
            assert result is not None, (i, j, sg, pl)
            return result

        rows = [example(j) for j in range(6)]
        add(i, "agreement", rows[:2], rows[2:])
    home = BASE / "assignments"
    home.mkdir(exist_ok=True)
    for m, groups in out.items():
        groups.sort(key=lambda g: (g["id"][-2:], g["task"]))
        p = home / (m + ".json")
        raw = (
            json.dumps(groups, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        if p.exists() and p.read_bytes() != raw:
            raise ValueError("assignment drift")
        p.write_bytes(raw)
        print(m, len(groups), sha(p))
    md["source_revision"] = meta["source_revision"]
    (home / "provenance.json").write_text(
        json.dumps(md, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
