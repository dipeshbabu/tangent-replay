"""Small reference compiler for deterministic acyclic donor interventions.

A node name fixes the operation, weights, position and other static context.
The caller supplies every varying operand in order. The full donor cache is
deliberate here so that the analysis is independent of the GPU runtime.
"""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class Node:
    parents: tuple[str, ...]
    evaluate: Callable
    site: Hashable | None = None  # None means the operation is always retained.


class Ref(NamedTuple):
    kind: str
    key: str | int


@dataclass
class Plan:
    nodes: dict[str, Node]
    steps: list[tuple[int, str, tuple[Ref, ...]]]
    outputs: list[tuple[Ref, ...]]
    changed: frozenset[str]
    sources: frozenset[str]

    def execute(self, donor, recipient):
        """Return the requested values in candidate order, including duplicates."""
        if set(recipient) != self.sources or set(donor) != self.sources:
            raise ValueError("Input names do not match the plan")
        for key in self.sources - self.changed:
            if donor[key] != recipient[key]:
                raise ValueError(f"Unmarked input difference at {key}")
        cache = dict(donor)
        for name, node in self.nodes.items():
            cache[name] = node.evaluate(*(cache[p] for p in node.parents))
        results = {}
        values = {"donor": cache, "recipient": recipient, "step": results}

        def read(ref):
            return values[ref.kind][ref.key]

        for index, name, args in self.steps:
            results[index] = self.nodes[name].evaluate(*(read(p) for p in args))
        return [tuple(read(p) for p in row) for row in self.outputs]


def compile_bank(nodes, sources, changed, masks, readouts):
    """Compile one topologically ordered graph for a fixed input pair and mask bank.

    Inputs are scalar IDs. 'changed' may overestimate the set of differing IDs.
    The mask contains the sites to keep. Replaced sites have no incoming edges.
    """
    sources, changed = frozenset(sources), frozenset(changed)
    nodes, readouts = dict(nodes), tuple(readouts)
    known = set(sources)
    if not changed <= sources:
        raise ValueError("Unknown changed input")
    sites = set()
    for name, node in nodes.items():
        if name in known or not known.issuperset(node.parents):
            raise ValueError(f"Duplicate name or missing earlier parent at {name}")
        if node.site is not None:
            sites.add(node.site)
        known.add(name)
    if not readouts or not known.issuperset(readouts):
        raise ValueError("Missing or unknown readout")

    intern, outputs = {}, []
    for mask in masks:
        mask = frozenset(mask)
        if not mask <= sites:
            raise ValueError("Unknown intervention site")
        # Forward pass. A donor reference certifies equality without reading a tensor.
        refs = {s: Ref("recipient" if s in changed else "donor", s) for s in sources}
        for name, node in nodes.items():
            args = tuple(refs[p] for p in node.parents)
            cut = node.site is not None and node.site not in mask
            if cut or all(p.kind == "donor" for p in args):
                refs[name] = Ref("donor", name)
            else:
                # Sharing requires the same node and the same ordered inputs.
                index = intern.setdefault((name, args), len(intern))
                refs[name] = Ref("step", index)
        outputs.append(tuple(refs[r] for r in readouts))

    # Reverse pass. The first insertion of a step follows all its parents.
    live = {r.key for row in outputs for r in row if r.kind == "step"}
    steps = []
    for (name, args), index in reversed(intern.items()):
        if index in live:
            live.update(p.key for p in args if p.kind == "step")
            steps.append((index, name, args))
    steps.reverse()
    return Plan(nodes, steps, outputs, changed, sources)
