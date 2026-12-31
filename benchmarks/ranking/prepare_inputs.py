"""Build new assignments offline, before any inference. Uses common IDs across layouts."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random

from tokenizers import Tokenizer

from retrospective import OUT, ROOT, check, digest, load

HERE = Path(__file__).resolve().parent
TAGS = ("Qwen3-1.7B-Base", "phi-2")
LETTERS = "ABCD"
NAMES = [
    "Ann",
    "Bob",
    "Tom",
    "Sue",
    "Sam",
    "Ben",
    "Dan",
    "Amy",
    "Mike",
    "Jack",
    "Jane",
    "Fred",
    "Paul",
    "Mary",
    "John",
    "Rose",
    "Jake",
    "Mark",
    "Kim",
    "Jay",
    "Will",
    "Tim",
    "Alan",
    "Lisa",
    "Joe",
    "Max",
    "Liz",
    "Alex",
    "Tony",
    "Lucy",
    "David",
    "Ken",
    "Pat",
    "Jim",
    "Matt",
    "Sara",
]
# Distinct from the earlier 48 templates. Each subject answers the question by exclusion.
FRAMES = """The two witnesses were {a} and {b}. In court, {s} pointed to
A package was meant for either {a} or {b}. Since {s} was the sender, the recipient was
The only occupants of the lift were {a} and {b}. Before getting out, {s} waved to
At the archery range, {a} trained with {b}. After practice, {s} returned a bow to
The bakery hired {a} and {b}. At closing time, {s} passed an apron to
Two pilots, {a} and {b}, were in the cockpit. After landing, {s} turned to
The roommates {a} and {b} bought a sofa. To move it upstairs, {s} called out to
At the debate, {a} faced {b}. During questions, {s} responded to
For the final exam {a} studied with {b}. Later, {s} loaned a calculator to
A portrait depicted {a} beside {b}. In the picture, {s} was looking at
The two bakers, {a} and {b}, shared a stall. When the queue grew, {s} signaled to
The rescue team consisted of {a} and {b}. From the ledge, {s} tossed a rope to
Two editors, {a} and {b}, checked the proofs. Before publication, {s} forwarded a correction to
In a radio play featuring {a} and {b}, {s} whispered a secret to
The two skaters were {a} and {b}. After a fall, {s} reached out to
During a tennis match between {a} and {b}, {s} served the ball to
A letter concerned both {a} and {b}. Having read it first, {s} forwarded it to
The orchestra seated {a} next to {b}. At intermission, {s} spoke to
Two swimmers, {a} and {b}, shared a lane. At the wall, {s} nodded to
The two astronauts were {a} and {b}. From the airlock, {s} radioed a warning to
The hosts of the show were {a} and {b}. After the opening remarks, {s} turned the program over to
The bridge connected the homes of {a} and {b}. Every Sunday, {s} brought vegetables to
During a private rehearsal for {a} and {b}, {s} explained the changes to
The jeweler asked {a} and {b} to choose a ring. After trying it on, {s} handed it to
The two players at the card table were {a} and {b}. As dealer, {s} dealt a card to
A journalist arranged an interview between {a} and {b}. During the recording, {s} asked a question of
The design team had only two members, {a} and {b}. Before the review, {s} emailed a sketch to
While fishing together, {a} and {b} caught a trout. To take a photo, {s} handed the camera to
The two climbers, {a} and {b}, stopped for lunch. On the summit, {s} gave some food to
At the piano lesson attended by {a} and {b}, {s} demonstrated a chord to
The cabin had just two guests, {a} and {b}. Before bedtime, {s} handed a blanket to
There were only two cyclists on the path, {a} and {b}. After a flat tire, {s} lent a pump to
The team captain chose {a} and {b} for a drill. During the drill, {s} kicked the ball to
The panel included {a} and {b}. During the discussion, {s} addressed a remark to""".splitlines()


def prior_tokens(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if (
                k in ("x", "d", "other", "input_ids", "donor_input_ids")
                and isinstance(v, list)
                and all(isinstance(t, int) for t in v)
            ):
                yield tuple(v)
            else:
                yield from prior_tokens(v)
    elif isinstance(x, list):
        for row in x:
            yield from prior_tokens(row)


def main():
    arc = load(ROOT / "artifacts/phi2_arc_fidelity_v1/assignment.json")
    exclude = set(arc["prior_queries_excluded"])
    banned = set()
    for group in arc["pilots"] + arc["groups"]:
        for role in ("discovery", "selection", "heldout"):
            for r in group[role]:
                exclude.add(r["arc_id"])
                banned.add(r["question_key"])
    tok = {}
    seen = {}
    old = set()
    for k in TAGS:
        prior = load(ROOT / "benchmarks/transfer/assignments" / f"{k}.json")
        f = ROOT / "artifacts/tokenizers" / k / "tokenizer.json"
        check(prior["tokenizer_digest"] == digest(f), "tokenizer changed")
        tok[k] = Tokenizer.from_file(str(f))
        seen[k] = set(prior_tokens(prior))
        old.update(g["frame"] for g in prior["test"] + prior["dev"])
    seen["phi-2"].update(
        prior_tokens(load(ROOT / "artifacts/phi2_rtx_independent_v1/inputs_r3.json"))
    )
    check(
        len(FRAMES) == len(set(FRAMES)) == 34 and not old.intersection(FRAMES),
        "duplicate frame",
    )

    def enc(k, s):
        return tok[k].encode(s, add_special_tokens=False).ids

    def encode(rec, donor, answer, foil):
        obj = {}
        for k in TAGS:
            x, d = enc(k, rec), enc(k, donor)
            labels = [enc(k, " " + label) for label in [answer, foil]]
            if len(x) != len(d) or x == d or len(x) > 150 or labels[0] == labels[1]:
                return None
            if any(tuple(seq) in seen[k] for seq in [x, d]):
                return None
            for text, seq in [(rec, x), (donor, d)]:
                for y, z in zip([answer, foil], labels, strict=True):
                    if len(z) != 1 or enc(k, text + " " + y) != seq + z:
                        return None
            obj[k] = {"x": x, "d": d, "a": labels[0][0], "b": labels[1][0]}
        return obj

    def claim(obj, tag):
        for k in TAGS:
            seen[k].update(tuple(obj[k][key]) for key in ["x", "d"])
            obj[k]["id"] = tag
        return obj

    pools = defaultdict(list)
    for split in ["test", "train"]:
        f = OUT / f"{split}.jsonl"
        check(digest(f) == arc["source_metadata"][split]["sha256"], "dataset mismatch")
        src = [json.loads(s) for s in f.read_bytes().splitlines()]
        for r in sorted(
            src, key=lambda r: sha256(("newbank-v1/" + r["arc_id"]).encode()).digest()
        ):
            q = " ".join(r["question"].casefold().split())
            if q in banned or r["arc_id"] in exclude:
                continue
            alt = r["answerPosition_counterfactual"]
            a, b = r["label"], alt["label"]
            if a not in LETTERS or b not in LETTERS or a == b:
                continue
            obj = encode(r["prompt"], alt["prompt"], a, b)
            if obj:
                pools[split, a].append(claim(obj, r["arc_id"]))
                banned.add(q)
                exclude.add(r["arc_id"])
    print("Fresh ARC pools", {str(k): len(v) for k, v in pools.items()})
    groups = {m: [] for m in TAGS}

    def add(phase, task, i, disc, test):
        for m in TAGS:
            groups[m].append(
                {
                    "id": f"{phase}-{task}-{i:02}",
                    "task": task,
                    "phase": phase,
                    "discovery": [v[m] for v in disc],
                    "test": [v[m] for v in test],
                }
            )

    for phase, n in [("dev", 2), ("fixed", 16), ("budget", 12)]:
        for j in range(n):
            disc = [pools["train", LETTERS[(j + x) % 4]].pop() for x in (0, 2)]
            test = [
                pools["train" if phase == "dev" else "test", a].pop()
                for a in LETTERS * 2
            ]
            add(phase, "arc", j, disc, test)
    for i, f in enumerate(FRAMES):
        phase, j = (
            ("dev", i) if i < 2 else ("fixed", i - 2) if i < 18 else ("budget", i - 18)
        )
        rng = Random(117011 + i)
        rows = []
        used = set()
        for _ in range(2000):
            a, b = rng.sample(NAMES, 2)
            pair = tuple(sorted([a, b]))
            if pair in used:
                continue
            s, o = (a, b) if (i + len(rows)) % 2 else (b, a)
            obj = encode(f.format(a=a, b=b, s=s), f.format(a=a, b=b, s=o), o, s)
            if obj:
                rows.append(claim(obj, f"frame-{i}-{len(rows)}"))
                used.add(pair)
                if len(rows) == 14:
                    break
        check(len(rows) == 14, "missing handoff pairs")
        add(phase, "names", j, rows[:2], rows[2:])
    home = HERE / "assignments"
    home.mkdir(exist_ok=True)
    for k, v in groups.items():
        content = (json.dumps(v, sort_keys=True, separators=(",", ":")) + "\n").encode()
        p = home / (k + ".json")
        check(not p.exists() or p.read_bytes() == content, "assignment drift")
        p.write_bytes(content)
        print(k, len(v), digest(p))


if __name__ == "__main__":
    main()
