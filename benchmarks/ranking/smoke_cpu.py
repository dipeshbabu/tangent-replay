"""Local integration tests with random small models and no CUDA. No benchmark timings."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

import design
from design import DEV, MODELS, methods, require
from trial import trial


def tiny(kind, dtype):
    cfg = AutoConfig.for_model(
        kind,
        vocab_size=128,
        num_attention_heads=8,
        num_hidden_layers=3,
        num_key_value_heads=8 if kind == "phi" else 2,
        hidden_size=64,
        intermediate_size=80,
        max_position_embeddings=150,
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


def sample(i):
    return {"x": [5 + i, 8, 6, 9, 2], "d": [5 + i, 8, 7, 9, 2], "a": 11, "b": 12}


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    torch.set_num_threads(1)
    torch.manual_seed(812)
    print(
        "CPU", torch.__version__, transformers.__version__, np.__version__, flush=True
    )
    choice = {"batch": "graph8", "checked": "check-graph8", "replay": "replay32"}
    for kind, tag, dt in [
        ("phi", MODELS[1], torch.float32),
        ("qwen3", MODELS[0], torch.float32),
        ("qwen3", MODELS[0], torch.bfloat16),
    ]:
        m = tiny(kind, dt)
        with tempfile.TemporaryDirectory() as tmp:
            for phase in ("dev", "fixed", "budget", "grid"):
                if phase == "grid" and dt == torch.bfloat16:
                    continue
                g = {
                    "id": phase + "-arc-00",
                    "phase": phase,
                    "task": "arc",
                    "discovery": [sample(0), sample(1)],
                    "test": [sample(2), sample(3)],
                }
                if phase == "grid":
                    g.update(
                        id="grid-00-0",
                        shape=[48, 64, 0.2, 0.25],
                        task="scaling",
                        test=[],
                        discovery=[
                            {
                                "x": [5] * 48,
                                "d": [5] * 12 + [4] + [5] * 35,
                                "a": 11,
                                "b": 12,
                            }
                        ],
                    )
                names = methods(g, choice)
                # Only the local smoke test has a 128-candidate deadline cap.
                with patch.object(design, "CAP", 128):
                    data = trial(m, tag, g, names, Path(tmp) / phase, testing=True)
                assert len(data) == (len(DEV) if phase == "dev" else len(names))
                assert all(r["resource_ok"] for r in data.values())
                assert all(
                    r["bank_ok"]
                    for k, r in data.items()
                    if k == "single" or k.startswith("replay") or k == "policy"
                )
                print(
                    kind,
                    dt,
                    phase,
                    len(data),
                    "audited",
                    sum(v["top10"] for v in data.values()),
                    "top10",
                    flush=True,
                )
    require(not torch.cuda.is_initialized(), "unexpected CUDA use")
    print("CPU smoke passed, CUDA never initialized")


if __name__ == "__main__":
    main()
