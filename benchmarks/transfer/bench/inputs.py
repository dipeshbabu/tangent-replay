"""New synthetic recipient/donor groups. No pretrained outputs are used in assignment."""

import argparse
import json
import random
import zipfile
from hashlib import sha256
from pathlib import Path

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
FRAMES = """At a bookstore, {a} met {b}. Before leaving, {s} gave the receipt to
{a} went to the beach with {b}. On the way back, {s} handed the towel to
After {a} and {b} found a lost dog, {s} passed the leash to
When {a} joined {b} at the museum, {s} lent the map to
There were two players left, {a} and {b}. During the break, {s} threw the ball to
{a} invited {b} to the concert. At the entrance, {s} gave a ticket to
A courier met {a} and {b} outside. Later, {s} delivered the package to
{a} called {b} about the project. The next morning, {s} sent the draft to
In a small kitchen, {a} was cooking with {b}. At noon, {s} passed the salt to
During the interview with {a} and {b}, {s} handed the microphone to
The guide showed {a} and {b} the trail. At the fork, {s} gave the compass to
As {a} was walking home with {b}, {s} returned the umbrella to
Neither {a} nor {b} knew the address until {s} showed the letter to
{a} sat across from {b} at dinner. Between courses, {s} offered some bread to
On the morning of the race, {a} saw {b}. At the start, {s} offered a bottle of water to
{a} agreed to meet {b} in the cafe, where {s} gave the key to
One rainy evening, {a} visited {b}. After tea, {s} gave a book to
The principal asked {a} and {b} to share. So {s} gave a pencil to
Once the meeting between {a} and {b} ended, {s} sent the notes to
{a} was waiting for {b} at the station. Just before the train arrived, {s} gave the bag to
As soon as {a} caught up with {b}, {s} returned the folder to
With only {a} and {b} in the room, {s} quietly handed the envelope to
Joining the same team brought {a} and {b} together. Yesterday, {s} sent a message to
Two friends named {a} and {b} were on a trip. At the hotel, {s} lent a charger to
{a} shared an office with {b} for years. On Friday, {s} gave a gift to
The last guests to arrive were {a} and {b}. Before sitting down, {s} passed a glass to
At the end of the chess game between {a} and {b}, {s} offered a handshake to
{a} often exchanged letters with {b}. From the airport, {s} sent a postcard to
Before {a} could leave for work with {b}, {s} had to return the keys to
While the band played, {a} danced with {b}. When the music stopped, {s} gave a flower to
Only two students, {a} and {b}, stayed late. Before the bell rang, {s} read the answer to
The contract named {a} and {b} as partners. Upon signing it, {s} gave a copy to
{a} was introduced to {b} by a colleague. Shortly afterwards, {s} sent an invitation to
It was time for {a} and {b} to exchange presents. Smiling, {s} gave a box to
After class, {a} waited by the door for {b}. Finally, {s} handed a notebook to
At sunrise the two hikers, {a} and {b}, packed up. Before setting out, {s} gave a lantern to
A story about {a} and {b} ended when {s} returned the crown to
{a} planned a surprise with {b}. In secret, {s} showed the photograph to
During lunch {a} bumped into {b} near the library. Just then, {s} returned a pen to
The coach paired {a} with {b} for practice. At the whistle, {s} passed the puck to
Although {a} rarely spoke with {b}, on this occasion {s} gave an explanation to
After a long debate involving {a} and {b}, {s} offered an apology to
Working side by side in a workshop, {a} and {b} took turns. Eventually, {s} handed a hammer to
{a} had an appointment with {b} at nine. At the reception desk, {s} handed the form to
{a} arranged to travel with {b} by bus. Before boarding, {s} gave a pass to
Out of all the guests, only {a} and {b} arrived early. At the door, {s} gave a card to
In the final scene featuring {a} and {b}, {s} handed the trophy to
It took an hour for {a} to find {b}. As soon as they met, {s} returned the wallet to""".splitlines()


def old_ids(data):
    if isinstance(data, dict):
        for k, v in data.items():
            if k in ("donor_input_ids", "input_ids"):
                yield tuple(v)
            else:
                yield from old_ids(v)
    elif isinstance(data, list):
        for obj in data:
            yield from old_ids(obj)


def generate(tokenizer, prior):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))

    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    names = [n for n in NAMES if len(enc(" " + n)) == 1 and len(enc(n)) == 1]
    if len(names) < 9:
        raise ValueError("Too few single-token names")
    groups = []
    assert len(FRAMES) == len(set(FRAMES)) == 48
    for i, frame in enumerate(FRAMES):
        used = set()
        rng = random.Random(730921 + i)
        rows = []
        for _ in range(5000):
            a, b = rng.sample(names, 2)
            pair = tuple(sorted([a, b]))
            if pair in used:
                continue
            s, f = (a, b) if (len(rows) + i) % 2 else (b, a)
            text = frame.format(a=a, b=b, s=s)
            x = enc(text)
            d = enc(frame.format(a=a, b=b, s=f))
            other = enc(frame.format(a=b, b=a, s=f))
            target = enc(" " + f)[0]
            foil = enc(" " + s)[0]
            if (
                not len(x) == len(d) == len(other)
                or len({tuple(x), tuple(d), tuple(other)}) != 3
            ):
                continue
            if any(tuple(q) in prior for q in [x, d, other]):
                continue
            if enc(text + " " + f) != x + [target] or enc(text + " " + s) != x + [foil]:
                continue
            rows.append({"x": x, "d": d, "other": other, "a": target, "b": foil})
            used.add(pair)
            prior.update(tuple(q) for q in [x, d, other])
            if len(rows) == 64:
                break
        if len(rows) != 64:
            raise ValueError((i, len(rows), len(names)))
        groups.append(
            {
                "id": i,
                "frame": frame,
                "discovery": rows[:32],
                "selection": rows[32:40],
                "test": rows[40:],
            }
        )
    # Independent secondary transfer workload with variable contexts and answer labels.
    colors = []
    for i in range(12):
        rng = random.Random(64123 + i)
        rows = []
        for j in range(64):
            options = rng.sample(
                [
                    "blue",
                    "black",
                    "white",
                    "red",
                    "yellow",
                    "purple",
                    "brown",
                    "silver",
                    "pink",
                    "orange",
                    "gold",
                    "green",
                ],
                4,
            )
            a = (j + i) % 4
            b = (a + 1 + j // 4 % 3) % 4
            letters = "ABCD"

            def render(value, i=i, j=j, letters=letters, options=options):
                return (
                    f"Record {i + 1}-{j + 1}. The ribbon is {value}. Choose its color.\n"
                    + "\n".join(
                        f"{l}. {v}" for l, v in zip(letters, options, strict=True)
                    )
                    + "\nAnswer:"
                )

            possible = [w for w in options if len(enc(" " + w)) == 1]
            if len(possible) < 4:
                continue
            x, d = enc(render(options[a])), enc(render(options[b]))
            if len(x) != len(d) or tuple(x) in prior or tuple(d) in prior:
                continue
            labels = [enc(" " + letters[c]) for c in [a, b]]
            if any(len(v) != 1 for v in labels):
                continue
            prior.update((tuple(x), tuple(d)))
            rows.append({"x": x, "d": d, "a": labels[0][0], "b": labels[1][0]})
        if len(rows) < 40:
            raise ValueError("Insufficient color pairs")
        colors.append(
            {
                "id": i,
                "discovery": rows[:8],
                "selection": rows[8:16],
                "test": rows[16:40],
            }
        )
    return {
        "dev": groups[:8],
        "test": groups[8:],
        "color_dev": colors[:4],
        "color_test": colors[4:],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("previous", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.previous) as z:
        old = set(old_ids(json.loads(z.read("inputs.json"))))
    if len(old) < 2176:
        raise ValueError(("Incomplete exclusions", len(old)))
    for folder in sorted(args.directory.iterdir()):
        t = folder / "tokenizer.json"
        result = generate(t, set(old) if folder.name == "phi-2" else set())
        result["tokenizer_digest"] = sha256(t.read_bytes()).hexdigest()
        path = args.out / (folder.name + ".json")
        content = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Conflicting assignment")
        path.write_bytes(content)
        print(folder.name, len(content), sha256(content).hexdigest(), flush=True)
