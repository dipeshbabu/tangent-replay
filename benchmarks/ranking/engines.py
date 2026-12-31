"""Whole-head and MLP donor interventions. Each Context belongs to a single input pair."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch


def layout(model):
    kind = model.config.model_type
    if kind not in ("qwen2", "qwen3", "llama", "smollm3", "phi", "gpt_neox"):
        raise ValueError(f"No validated residual layout for {kind}")
    if model.training or model.config._attn_implementation != "eager":
        raise ValueError("Require deterministic eager attention")
    if kind == "gpt_neox":
        if not model.config.use_parallel_residual:
            raise ValueError("Expected parallel GPT-NeoX")
        return model.gpt_neox, model.gpt_neox.final_layer_norm, model.embed_out, False
    return (
        model.model,
        (model.model.final_layernorm if kind == "phi" else model.model.norm),
        model.lm_head,
        kind != "phi",
    )


def attn(layer):
    return layer.self_attn if hasattr(layer, "self_attn") else layer.attention


def projection(layer):
    op = attn(layer)
    return op.o_proj if hasattr(op, "o_proj") else op.dense


def ids(model, tokens):
    return torch.tensor([tokens], device=model.device, dtype=torch.long)


def prep(model, row):
    """Native donor capture, including the model's exact mask and rotary arguments."""
    body, norm, head, serial = layout(model)
    t = len(row["x"])
    if t != len(row["d"]) or t < 1 or row["a"] == row["b"]:
        raise ValueError(
            "Require aligned donor and recipient and distinct answer tokens"
        )
    p = next(
        (j for j, (x, d) in enumerate(zip(row["x"], row["d"], strict=True)) if x != d),
        t,
    )
    cache = {}

    def before_attn(k):
        def save(module, args, kwargs):
            options = {
                name: val for name, val in kwargs.items() if name != "hidden_states"
            }
            if options.get("past_key_values") is not None:
                raise ValueError("Stateful execution")
            cache[k, "call"] = (args[1:], options)

        return save

    def save_heads(k):
        def save(module, args):
            cache[k, "h"] = args[0].detach().clone()

        return save

    def capture(k, name):
        def save(module, args, y):
            cache[k, name] = (y[0] if isinstance(y, tuple) else y).detach().clone()

        return save

    with ExitStack() as stack:
        for k, l in enumerate(body.layers):
            stack.enter_context(
                attn(l).register_forward_pre_hook(before_attn(k), with_kwargs=True)
            )
            stack.enter_context(projection(l).register_forward_pre_hook(save_heads(k)))
            stack.enter_context(attn(l).register_forward_hook(capture(k, "a")))
            stack.enter_context(l.mlp.register_forward_hook(capture(k, "m")))
        donor = model(ids(model, row["d"]), use_cache=False).logits[:, -1].clone()
    x = ids(model, row["x"])
    return Context(
        model, body, norm, head, serial, x, p, cache, donor, row["a"], row["b"]
    )


@dataclass
class Context:
    model: object
    body: object
    norm: object
    head: object
    sequential: bool
    x: torch.Tensor
    prefix: int
    cache: dict
    donor: torch.Tensor
    a: int
    b: int

    @property
    def heads(self):
        return self.model.config.num_attention_heads

    @property
    def layers(self):
        return self.body.layers

    def contrast(self, y):
        return y[:, self.a].float() - y[:, self.b].float()

    def bits(self, masks):
        if (
            masks.ndim != 2
            or masks.dtype != np.bool_
            or masks.shape[1] != len(self.layers) * (self.heads + 1)
        ):
            raise ValueError("Mask shape or dtype")
        return masks.reshape(len(masks), len(self.layers), self.heads + 1)


def captured_mask(c, batch):
    # Aligned inputs have the same causal attention mask. Reuse the exact
    # four-dimensional mask built by Transformers outside CUDA graph capture.
    mask = c.cache[0, "call"][1]["attention_mask"]
    if mask.ndim != 4 or mask.shape[-2:] != (c.x.shape[1], c.x.shape[1]):
        raise ValueError("Unexpected attention mask for graph replay")
    return mask.expand(batch, -1, -1, -1)


class Literal:
    """Independent complete forward through unmodified model and torch hooks."""

    def __init__(self, c, graph=False):
        self.ctx = c
        self.graph = graph

    def at(self, k):
        def hook(module, args):
            h = args[0]
            raw = h.unflatten(-1, (self.ctx.heads, -1))
            saved = self.ctx.cache[k, "h"].unflatten(-1, (self.ctx.heads, -1))
            return (
                torch.where(self.mask[:, k, None, :-1, None], raw, saved).flatten(-2),
            )

        return hook

    def ml(self, k):
        def hook(module, args, y):
            return torch.where(
                self.mask[:, k, -1, None, None], y, self.ctx.cache[k, "m"]
            )

        return hook

    def __call__(self, bits):
        self.mask = bits
        with ExitStack() as stack:
            for k, layer in enumerate(self.ctx.layers):
                stack.enter_context(
                    projection(layer).register_forward_pre_hook(self.at(k))
                )
                stack.enter_context(layer.mlp.register_forward_hook(self.ml(k)))
            return (
                self.ctx.model(
                    self.ctx.x.expand(len(bits), -1).contiguous(), use_cache=False,
                    attention_mask=captured_mask(self.ctx, len(bits)) if self.graph else None,
                )
                .logits[:, -1]
                .contiguous()
            )

    def close(self):
        self.mask = None


def sight(c, tracer, bits, present=None, stream=None):
    """NNsight on the native transformer body. The same replacement boundaries as Literal."""
    from contextlib import nullcontext

    mask = captured_mask(c, len(bits)) if stream is not None else None
    with tracer.trace(c.x.expand(len(bits), -1).contiguous(), use_cache=False, attention_mask=mask):  # noqa: SIM117
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            for k in range(len(c.layers)):
                l = tracer.layers[k]
                attention = (
                    l.attention
                    if c.model.config.model_type == "gpt_neox"
                    else l.self_attn
                )
                if present is not None and not present[k, :-1].any():
                    attention.skip((c.cache[k, "a"].expand(len(bits), -1, -1), None))
                else:
                    proj = (
                        attention.dense
                        if c.model.config.model_type in ("gpt_neox", "phi")
                        else attention.o_proj
                    )
                    h = proj.input
                    h[:] = torch.where(
                        bits[:, k, None, :-1, None],
                        h.unflatten(-1, (c.heads, -1)),
                        c.cache[k, "h"].unflatten(-1, (c.heads, -1)),
                    ).flatten(-2)
                if present is not None and not present[k, -1]:
                    l.mlp.skip(c.cache[k, "m"].expand(len(bits), -1, -1))
                else:
                    m = l.mlp.output
                    m[:] = torch.where(bits[:, k, -1, None, None], m, c.cache[k, "m"])
            final = tracer.output[0][:, -1].save()
    return c.head(final)


class Graphs:
    """One capture per operation and argument shape, scoped to this request."""

    def __init__(self, enabled):
        self.active = enabled
        self.graphs = {}
        if enabled:
            self.stream = torch.cuda.Stream()

    def run(self, tag, op, *args):
        if not self.active:
            return op(*args)
        key = (tag, tuple((tuple(x.shape), x.dtype) for x in args))
        if key not in self.graphs:
            slots = [x.contiguous().clone() for x in args]
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                op(*slots)
                op(*slots)
            self.stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream):
                g.capture_begin()
                try:
                    result = op(*slots)
                finally:
                    g.capture_end()
            self.graphs[key] = (g, slots, result)
        g, slots, y = self.graphs[key]
        for x, s in zip(args, slots, strict=True):
            s.copy_(x)
        g.replay()
        return y.clone()


@dataclass(frozen=True)
class Schedule:
    skip_mlp: bool = True
    route: bool = True
    prefix: bool = True
    late: bool = True
    pack: bool = True
    share: bool = True
    readout: bool = True


def classes(raw, selected, enabled):
    # Indices in selected which share the same prefix of intervention decisions.
    if not enabled or not len(selected):
        seq = np.arange(len(selected))
        return selected, seq
    _, first, inv = np.unique(
        np.packbits(raw[selected].reshape(len(selected), -1), axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    return selected[first], inv


def indices(c, x):
    return torch.as_tensor(x, dtype=torch.long, device=c.x.device)


def attention_op(c, k, x, keep):
    layer = c.layers[k]
    args, kwargs = c.cache[k, "call"]

    def hook(module, params):
        h = params[0]
        active = keep[:, None, :, None].expand(
            -1, h.shape[1], -1, h.shape[-1] // c.heads
        )
        return (torch.where(active.flatten(-2), h, c.cache[k, "h"]),)

    with projection(layer).register_forward_pre_hook(hook):
        return attn(layer)(layer.input_layernorm(x), *args, **kwargs)[0]


def mlp_op(c, k, x):
    l = c.layers[k]
    norm = (
        l.input_layernorm
        if c.model.config.model_type == "phi"
        else l.post_attention_layernorm
    )
    return l.mlp(norm(x))


def grouped(op, x, t, pack):
    # x contains only the live rows. Padding never participates in a reduction.
    if not pack:
        return op(x)
    n = len(x)
    pad = (-n) % t
    if pad:
        x = torch.cat((x, x.new_zeros((pad, x.shape[-1]))))
    return torch.cat([op(w.unsqueeze(0))[0] for w in x.split(t)])[:n]


def replay(c, bits, graphs, opt, counts):
    n, depth, _ = bits.shape
    t = c.x.shape[1]
    if c.prefix == t:
        return c.donor.expand(n, -1)
    first = c.prefix if opt.prefix else 0
    kept = bits[:, :, :-1].any(axis=2)
    last = np.where(kept, np.arange(depth), -1).max(axis=1)
    r = c.model.get_input_embeddings()(c.x).expand(n, -1, -1)
    masks = torch.as_tensor(bits, device=c.x.device)
    for k in range(depth):
        live = np.flatnonzero(kept[:, k]) if opt.route else np.arange(n)
        # A projected result depends on prior sites and on this layer's head mask.
        key = bits[:, : k + 1].reshape(n, -1)[:, :-1]
        reps, inv = classes(key, live, opt.share)
        counts["attn_calls"] += len(reps)
        counts["skipped_attention"] += n - len(live)
        a = c.cache[k, "a"].expand(n, -1, -1).clone()
        if len(reps):

            def invoke(x, m, k=k):
                return attention_op(c, k, x, m)

            vals = torch.cat(
                [
                    graphs.run(("a", k), invoke, r[j : j + 1], masks[j : j + 1, k, :-1])
                    for j in reps
                ]
            )
            a.index_copy_(0, indices(c, live), vals.index_select(0, indices(c, inv)))
        u = r + a if c.sequential else r
        m = c.cache[k, "m"].expand(n, -1, -1).clone()
        active = bits[:, k, -1]
        # Extra positions evaluated for a shared prefix must cover the UNION
        # of downstream live rows. Keep the most demanding member as representative.
        required = np.where((last > k) | (not opt.late), first, t - 1)
        select = np.flatnonzero(active) if opt.skip_mlp else np.arange(n)
        select = select[np.argsort(required[select], kind="stable")]
        upstream = key if c.sequential else bits[:, :k].reshape(n, -1)
        who, restore = classes(upstream, select, opt.share)
        counts["logical_mlp_rows"] += int((t - required[select]).sum())
        if len(who):

            def feed(z, k=k):
                return mlp_op(c, k, z)

            def run(z, k=k, feed=feed):
                return graphs.run(("m", k), feed, z)

            if opt.pack:
                ix, pos = np.where(np.arange(t)[None, :] >= required[who, None])
                vals = grouped(run, u[indices(c, who[ix]), indices(c, pos)], t, True)
                table = c.cache[k, "m"].expand(len(who), -1, -1).clone()
                table[indices(c, ix), indices(c, pos)] = vals
                counts["physical_mlp_rows"] += ((len(ix) + t - 1) // t) * t
            else:
                table = torch.cat([run(u[j : j + 1]) for j in who])
                counts["physical_mlp_rows"] += len(who) * t
            take = active[select]
            m.index_copy_(
                0,
                indices(c, select[take]),
                table.index_select(0, indices(c, restore[take])),
            )
        r = (
            u + m
            if c.sequential
            else (
                (m + a) + r if c.model.config.model_type == "gpt_neox" else (a + m) + r
            )
        )
    if opt.readout:
        z = torch.cat([graphs.run("norm", c.norm, w)[:, -1] for w in r.split(1)])
        return grouped(lambda x: graphs.run("head", c.head, x), z, t, True)
    return torch.cat([graphs.run("head", c.head, c.norm(w))[:, -1] for w in r.split(1)])


class Engine:
    def __init__(self, c, method, batch, graph=False, options=None, tracer=None):
        self.c = c
        self.method = method
        self.options = options or Schedule()
        self.batch = batch
        self.graph = Graphs(graph)
        self.counts = Counter()
        self.tracer = tracer
        self.native = None
        if method in ("native", "compile"):
            self.native = Literal(c, graph)
            self.fn = (
                torch.compile(self.native, fullgraph=True)
                if method == "compile"
                else self.native
            )
        elif method not in ("replay", "nnsight", "nnsight_skip"):
            raise ValueError(method)
        if method == "nnsight_skip" and graph:
            raise ValueError("Skip pattern varies per batch")

    def run(self, masks, full=False):
        bits = self.c.bits(masks)
        out = []
        for i in range(0, len(bits), self.batch):
            part = bits[i : i + self.batch]
            if self.method == "replay":
                y = replay(self.c, part, self.graph, self.options, self.counts)
            else:
                op = self.fn if self.native else self.trace
                if self.method == "nnsight_skip":
                    self.present = part.any(axis=0)
                y = self.graph.run(
                    "model", op, torch.as_tensor(part, device=self.c.x.device)
                )
            out.append(y if full else self.c.contrast(y))
        return torch.cat(out)

    def trace(self, x):
        return sight(
            self.c,
            self.tracer,
            x,
            getattr(self, "present", None),
            getattr(self.graph, "stream", None),
        )

    def close(self):
        if self.native:
            self.native.close()
        self.graph.graphs.clear()
