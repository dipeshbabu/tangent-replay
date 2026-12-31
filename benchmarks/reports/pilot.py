"""Local sanity checks only. No production inputs or pretrained GPU checkpoints."""

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from design import check


def tiny(kind, dtype):
    cfg = AutoConfig.for_model(
        kind,
        vocab_size=512,
        num_attention_heads=8,
        num_hidden_layers=3,
        num_key_value_heads=2,
        hidden_size=64,
        intermediate_size=80,
        max_position_embeddings=1024,
        use_cache=False,
        attn_implementation="eager",
        head_dim=8,
    )
    return (
        AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
        .to(dtype)
        .eval()
        .requires_grad_(False)
    )


def local_data():
    from tokenizers import Tokenizer

    path = next(Path("../../models/pythia-70m").glob("*/model.safetensors")).parent
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    names = [
        "lawyer",
        "doctor",
        "teacher",
        "friend",
        "player",
        "sister",
        "father",
        "driver",
        "pilot",
        "student",
    ]
    result = []
    for w in names:
        x = enc("The " + w + " near the road")
        d = enc("The " + w + "s near the road")
        if len(d) != len(x):
            continue
        result.append({"x": x, "d": d, "a": enc(" is")[0], "b": enc(" are")[0]})
    if len(result) < 6:
        result = []
        for i in range(6):
            x = enc(f"Item {i}. The dog near the bench")
            d = enc(f"Item {i}. The cat near the bench")
            result.append({"x": x, "d": d, "a": enc(" is")[0], "b": enc(" are")[0]})
    check(all(len(r["x"]) == len(r["d"]) for r in result), "fixture")
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(path),
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
        )
        .eval()
        .requires_grad_(False)
    )
    return model, result[:6]
