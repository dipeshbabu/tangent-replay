"""Exercise both layouts on randomly initialized local modules. No measured GPU results."""

import itertools
from dataclasses import fields, replace

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from engines import Engine, Schedule, prep


def tiny(kind):
    opts = {
        "vocab_size": 48,
        "hidden_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 48,
        "max_position_embeddings": 128,
        "use_cache": False,
        "num_key_value_heads": 1 if kind not in ("phi", "gpt_neox") else 2,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "attn_implementation": "eager",
    }
    if kind == "qwen3":
        opts["head_dim"] = 24
    if kind == "smollm3":
        opts["no_rope_layers"] = [1, 0]
    cfg = AutoConfig.for_model(kind, **opts)
    return (
        AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
        .eval()
        .requires_grad_(False)
    )


@torch.no_grad()
def check(kind):
    model = tiny(kind)
    bank = np.array(list(itertools.product([False, True], repeat=6)), dtype=bool)
    bank = np.vstack([bank, bank[[30, 3, 1]]])
    x = [4, 5, 6, 7, 8]
    err = 0.0
    for p in (0, 2, 4, 5):
        c = prep(model, {"x": x, "d": x[:p] + [w + 8 for w in x[p:]], "a": 4, "b": 6})
        native = Engine(c, "native", 1)
        try:
            y = native.run(bank, True)
        finally:
            native.close()
        torch.testing.assert_close(
            y[63], model(c.x, use_cache=False).logits[0, -1], rtol=0, atol=1e-6
        )
        for opt in [Schedule()] + [
            replace(Schedule(), **{field.name: False}) for field in fields(Schedule)
        ]:
            e = Engine(c, "replay", 23, options=opt)
            z = e.run(bank, True)
            err = max(err, float((y - z).abs().max()))
            torch.testing.assert_close(y, z, rtol=0, atol=1e-4)
            assert torch.equal(y.argmax(1), z.argmax(1))
            e.close()
    print(kind, len(bank) * 4 * 8, err, flush=True)


if __name__ == "__main__":
    torch.manual_seed(327)
    torch.set_num_threads(1)
    for k in ("phi", "qwen3", "smollm3", "qwen2", "llama", "gpt_neox"):
        check(k)
