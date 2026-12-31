"""Check the reference compiler against a symbolic oracle with no accidental equalities.

Only the standard library and the accompanying intervention_plan module are needed.
This is a logical-node count test, not a GPU timing experiment.
"""

from itertools import product
from tangent_replay.intervention_plan import Node, compile_bank


class Oracle:
    """Return a different integer for every distinct node and ordered argument list."""

    def __init__(self):
        self.terms = {}
        self.parents = {}

    def call(self, name, args):
        key = (name, args)
        if key not in self.terms:
            token = len(self.terms) + 1
            self.terms[key] = token
            self.parents[token] = args
        return self.terms[key]


def build(oracle, serial, length):
    nodes = {}

    def make(name, parents, site=None):
        nodes[name] = Node(tuple(parents), lambda *x: oracle.call(name, x), site)
        return name

    sources = [f"x{t}" for t in range(length)]
    previous = sources
    for k in range(2):
        later = []
        for t in range(length):
            tag = f"{k}.{t}"
            heads = [make(f"a{h}.{tag}", previous[: t + 1], (k, h)) for h in (0, 1)]
            mixed = make("u" + tag, [previous[t], *heads])
            mlp = make("m" + tag, [mixed if serial else previous[t]], (k, 2))
            later.append(make("r" + tag, [mixed, mlp]))
        previous = later
    return nodes, sources, previous


def check(serial, prefix, multi):
    oracle = Oracle()
    nodes, sources, outputs = build(oracle, serial, 3)
    readouts = outputs if multi else outputs[-1:]
    sites = [(k, h) for k in range(2) for h in range(3)]
    masks = [
        set(a for a, b in zip(sites, bits) if b)
        for bits in product((False, True), repeat=len(sites))
    ]
    bank = masks + [masks[0], masks[21], masks[-1]]
    changed = sources[prefix:]
    donor = {x: -i - 1 for i, x in enumerate(sources)}
    recipient = {x: v - 10 if x in changed else v for x, v in donor.items()}
    cached = dict(donor)

    def full(inputs, keep):
        env = dict(inputs)
        for name, node in nodes.items():
            if node.site is None or node.site in keep:
                env[name] = node.evaluate(*(env[p] for p in node.parents))
            else:
                env[name] = cached[name]
        return env

    cached = full(donor, set(sites))

    def evaluate(mask):
        env = full(recipient, mask)
        return tuple(env[x] for x in readouts)

    truth = [evaluate(m) for m in bank]
    needed = set()
    pending = [z for row in truth for z in row]
    fixed = set(cached.values()) | set(recipient.values())
    while pending:
        z = pending.pop()
        if z in needed or z in fixed:
            continue
        needed.add(z)
        pending.extend(oracle.parents[z])
    plan = compile_bank(nodes, sources, changed, bank, readouts)
    assert plan.execute(donor, recipient) == truth
    assert len(plan.steps) == len(needed)
    assert len(plan.steps) == len(
        compile_bank(nodes, sources, changed, masks, readouts).steps
    )
    return len(needed)


if __name__ == "__main__":
    for serial, multi in product((False, True), repeat=2):
        counts = [check(serial, p, multi) for p in range(4)]
        assert counts[-1] == 0
        print(
            "sequential" if serial else "parallel", "all" if multi else "last", counts
        )
