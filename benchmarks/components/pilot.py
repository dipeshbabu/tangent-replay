"""Local sanity checks only. No production inputs or pretrained GPU checkpoints."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from causal import measure, ranking_from
from design import check, effects, seed
from work import Arm, now, propose, ranking, score


def tiny(kind, dtype):
    cfg = AutoConfig.for_model(
        kind,
        vocab_size=128,
        num_attention_heads=8,
        num_hidden_layers=3,
        num_key_value_heads=2,
        hidden_size=64,
        intermediate_size=80,
        max_position_embeddings=200,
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


@torch.no_grad()
def run(model, rows, name):
    g = {"id": "local-only", "test": rows[2:], "discovery": rows[:2]}
    rank = ranking(model, rows[:2])
    bank = propose(len(rank), 32, 0.2, seed("pilot"), rank)
    orders = {}
    runs = {}
    for n, arm, k, delta in [
        ("reference", Arm("native", 1, False), 0, None),
        ("raw", Arm("native", 8, False), 0, None),
        ("checked", Arm("native", 8, False), 16, None),
        ("adaptive", Arm("native", 8, False), 16, 0.02),
        ("replay", Arm("replay", 16, False), 0, None),
    ]:
        a, _meta = score(
            model, None, arm, rows[:2], bank, None, now(False), [], "winner", k, delta
        )
        orders[n] = ranking_from(a)
        runs[n] = a
    maxerr = float(np.max(abs(runs["reference"]["values"] - runs["replay"]["values"])))
    check(maxerr <= 1e-4, "replay score")
    # A deliberately injected contrast exercises the disagreement path only in the pilot.
    j = int(np.argmax(bank.sum(0)))
    votes = bank[orders["reference"][:10], j].sum()
    orders["forced_difference"] = np.argsort(
        bank[:, j] if votes >= 8 else ~bank[:, j], kind="stable"
    )
    z, m, _ = measure(model, g, bank, orders)
    stats = effects(z["contrasts"].astype(float), m)
    check(
        np.max(abs(z["answer_logits"][:, m["full"]] - z["full"][:, 1:])) <= 1e-4, "full"
    )
    check(
        len(m["units"]) > 0 and np.isfinite(z["contrasts"]).all(), "no component probes"
    )
    return {
        "name": name,
        "shapes": list(z["contrasts"].shape),
        "unit_probes": len(m["units"]),
        "max_error": maxerr,
        "adaptive_k": len(runs["adaptive"]["shortlist"]),
        "pilot_controlled_effects": stats["sets"]["reference"]["net"],
    }


if __name__ == "__main__":
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    torch.set_num_threads(1)
    torch.manual_seed(613)
    records = []
    for kind in ("llama", "qwen3"):
        for dt in (torch.float32, torch.bfloat16):
            v = run(
                tiny(kind, dt),
                [
                    {
                        "x": [3 + j, 9, 8, 7, 6],
                        "d": [3 + j, 9, 11, 7, 6],
                        "a": 4,
                        "b": 5,
                    }
                    for j in range(6)
                ],
                kind + "-" + str(dt),
            )
            records.append(v)
            print(v, flush=True)
    import ctypes

    class State(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("percent", ctypes.c_uint32)] + [
            (str(i), ctypes.c_uint64) for i in range(7)
        ]

    if os.name == "nt":
        s = State()
        s.size = ctypes.sizeof(State)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        if getattr(s, "1") > 900 * 2**20:
            model, rows = local_data()
            v = run(model, rows, "local Pythia-70m CPU engineering control")
            records.append(v)
            print(v, flush=True)
    check(not torch.cuda.is_initialized(), "CUDA initialized")
    Path("../../artifacts/components/cpu_pilot.json").write_text(
        json.dumps(records, indent=2), encoding="utf8"
    )
