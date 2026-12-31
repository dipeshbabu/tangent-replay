"""CPU readout checks on randomly initialized tiny Phi and Qwen2 blocks.

Run with PyTorch 2.6.0 and Transformers 4.46.3. No pretrained weights, prompts,
network access or GPU are required. This is a correctness check, not a benchmark.
"""

import json
from contextlib import ExitStack
from itertools import product
from operator import add

import torch
from tangent_replay.intervention_plan import Node, compile_bank
from transformers import PhiConfig, PhiForCausalLM, Qwen2Config, Qwen2ForCausalLM


def projection(layer):
    attn = layer.self_attn
    return attn.dense if hasattr(attn, "dense") else attn.o_proj


def raw_last_row(body, layer, *rows):
    # Only the final query of this prefix is used. All its keys are causal.
    x = layer.input_layernorm(torch.stack(rows)[None])
    positions = torch.arange(len(rows))[None]
    saved = []

    def capture(module, args):
        saved.append(args[0][0, -1].clone())

    with projection(layer).register_forward_pre_hook(capture):
        layer.self_attn(
            x, position_ids=positions, position_embeddings=body.rotary_emb(x, positions)
        )
    return saved[0]


def graph(model, length, sequential):
    """Describe dependencies once. The compiler receives no block-type flag."""
    body, heads = model.model, model.config.num_attention_heads
    nodes = {}

    def put(name, inputs, op, site=None):
        nodes[name] = Node(tuple(inputs), op, site)
        return name

    def embed(token):
        return body.embed_tokens(torch.tensor(token))

    residual = [put(f"embed/{t}", [f"x{t}"], embed) for t in range(length)]
    for k, layer in enumerate(body.layers):
        out = []
        project = projection(layer)
        for t, r in enumerate(residual):
            raw = put(
                f"attention/{k}/{t}",
                residual[: t + 1],
                lambda *rows, l=layer: raw_last_row(body, l, *rows),
            )
            values = [
                put(
                    f"head/{k}/{t}/{h}", [raw], lambda x, i=h: x.chunk(heads)[i], (k, h)
                )
                for h in range(heads)
            ]
            a = put(
                f"project/{k}/{t}",
                values,
                lambda *parts, proj=project: proj(torch.cat(parts)),
            )
            if sequential:
                u = put(f"post/{k}/{t}", [r, a], add)
                norm = layer.post_attention_layernorm
            else:
                u, norm = r, layer.input_layernorm
            m = put(
                f"mlp/{k}/{t}", [u], lambda x, l=layer, n=norm: l.mlp(n(x)), (k, "mlp")
            )
            if sequential:
                y = put(f"out/{k}/{t}", [u, m], add)
            else:
                y = put(f"out/{k}/{t}", [a, m, r], lambda a, m, r: (a + m) + r)
            out.append(y)
        residual = out
    norm = body.norm if sequential else body.final_layernorm
    put("logits", [residual[-1]], lambda x: model.lm_head(norm(x)))
    return nodes


def native(model, tokens, saved, mask=None):
    """Run an ordinary complete model forward. Hooks only replace specified sites."""
    heads = model.config.num_attention_heads

    def patch_heads(k):
        def hook(module, args):
            values = args[0].chunk(heads, dim=-1)
            if mask is None:
                saved[k] = [x.clone() for x in values]
                return None
            return (
                torch.cat(
                    [
                        x if (k, h) in mask else saved[k][h]
                        for h, x in enumerate(values)
                    ],
                    dim=-1,
                ),
            )

        return hook

    def patch_mlp(k):
        def hook(module, args, value):
            if mask is None:
                saved[k, "mlp"] = value.clone()
                return None
            return value if (k, "mlp") in mask else saved[k, "mlp"]

        return hook

    with ExitStack() as stack:
        for k, layer in enumerate(model.model.layers):
            stack.enter_context(
                projection(layer).register_forward_pre_hook(patch_heads(k))
            )
            stack.enter_context(layer.mlp.register_forward_hook(patch_mlp(k)))
        return model(torch.tensor([tokens]), use_cache=False).logits[0, -1].clone()


@torch.inference_mode()
def check(sequential):
    torch.manual_seed(173)
    options = {
        "vocab_size": 47,
        "hidden_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "max_position_embeddings": 32,
        "intermediate_size": 48,
        "attn_implementation": "eager",
        "use_cache": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    if sequential:
        model = Qwen2ForCausalLM(Qwen2Config(num_key_value_heads=1, **options))
    else:
        model = PhiForCausalLM(PhiConfig(num_key_value_heads=2, **options))
    model.eval()
    sites = list(product(range(2), [0, 1, "mlp"]))
    masks = [
        {s for s, keep in zip(sites, bits) if keep}
        for bits in product([0, 1], repeat=6)
    ]
    x = [3, 4, 5, 6, 7]
    inputs = {f"x{t}": token for t, token in enumerate(x)}
    nodes = graph(model, len(x), sequential)
    max_error, cases = 0.0, 0
    for p in (0, 2, 4, 5):
        d = x[:p] + [i + 8 for i in x[p:]]
        donor = {f"x{t}": token for t, token in enumerate(d)}
        changed = {name for name in inputs if inputs[name] != donor[name]}
        plan = compile_bank(nodes, inputs, changed, masks + [masks[7]], ["logits"])
        results = plan.execute(donor, inputs)
        assert len(results) == 65 and torch.equal(results[-1][0], results[7][0])
        if p == len(x):
            assert not plan.steps
        else:
            # Current head masks change the MLP input only in sequential blocks.
            first = [step for step in plan.steps if step[1] == "mlp/0/4"]
            assert len(first) == (4 if sequential else 1)
        saved = {}
        native(model, d, saved)
        for mask, (actual,) in zip(masks, results):
            reference = native(model, x, saved, mask)
            torch.testing.assert_close(actual, reference, atol=1e-4, rtol=0)
            assert actual.argmax() == reference.argmax()
            max_error = max(max_error, float((actual - reference).abs().max()))
            cases += 1
            # Check automatic row elimination independently for each mask.
            single = compile_bank(nodes, inputs, changed, [mask], ["logits"])
            live = {n for _, n, _ in single.steps if n.startswith("mlp/")}
            last = max((k for k, h in mask if h != "mlp"), default=-1)
            expected = {
                f"mlp/{k}/{t}"
                for k, h in mask
                if h == "mlp"
                for t in range(p, len(x))
                if k < last or t == len(x) - 1
            }
            assert live == expected
    return {
        "architecture": model.config.model_type,
        "cases": cases,
        "max_logit_error": max_error,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    for is_sequential in (False, True):
        print(json.dumps(check(is_sequential)))
