"""Small random networks only. No experimental inputs or pretrained study weights."""

import json
import sys
from pathlib import Path as P
from tempfile import TemporaryDirectory

import torch

from execute import execute, propose_once
from pilot import local_data, tiny
from plan import FACTOR, METHODS, POLICY
from verify import inspect


def reports(model, rows, dims, path, dev, n=64):
    c = {
        "name": "toy",
        "n": n,
        "order": list(METHODS),
        "group": {"dev": dev, "id": "toy", "discovery": rows[:2], "test": rows[2:]},
    }
    f = None if dev else {"delta": 1.0, "fix32": "fix32g"}
    b = path / "bank"
    b.mkdir()
    box = path / "workflow"
    box.mkdir()
    propose_once(model, c, b, lambda: None)
    out = execute(model, c, box, dims, lambda: None, f, None, b, True)
    assert inspect(c, box, dims, f, None, b, True) == out
    assert all(v["checked_effects"] for v in out.values())
    assert out["fix32g"]["k"] == out["fix32e"]["k"] == 32
    assert out["native"]["compatible"] and out["replay"]["compatible"]
    assert all(v["verification"] > 0 for v in out.values())
    p = box / "1.json"
    before = p.read_bytes()
    p.write_bytes(before + b" ")
    try:
        inspect(c, box, dims, f, None, b, True)
    except ValueError:
        pass
    else:
        raise AssertionError("modified arm")
    p.write_bytes(before)
    return {k: [v["k"], v["maxerr"], v["compatible"]] for k, v in out.items()}


def grid(model, dims, path):
    f = {"delta": 0.5, "fix32": "fix32g"}
    model_fit = {
        k: {"coef": [a, 0, 0, 0, 0, 0], "limits": [[128, 1024]]}
        for k, a in [("native", 2), ("replay32", 0), ("eager8", 1)]
    }
    for name, order in [
        ("factor", FACTOR),
        ("policy", POLICY),
        ("calibration", ("native", "eager8", "graph8", "eager32", "replay32")),
    ]:
        c = {
            "name": name,
            "n": 64,
            "row": {"x": [10, 11, 12, 14], "d": [10, 11, 16, 14], "a": 11, "b": 12},
            "order": list(order),
            "bank": name,
            "shape": [4, 0.2, 0.5],
        }
        box = path / name
        box.mkdir()
        a = execute(model, c, box, dims, lambda: None, f, model_fit, None, True)
        assert a == inspect(c, box, dims, f, model_fit, None, True)
        if name == "policy":
            assert [a[m]["method"] for m in order] == [
                "native",
                "replay32",
                "eager8",
                "replay32",
            ]
        print("CPU", name, len(a), flush=True)


def main(real=False):
    torch.manual_seed(9123)
    torch.set_num_threads(1)
    summary = {}
    for kind in ["qwen3", "llama"]:
        for dtype in [torch.float32, torch.bfloat16]:
            model = tiny(kind, dtype)
            rows = [
                {"x": [8, 11 + i, 14, 16], "d": [8, 15 + i, 13, 16], "a": 20, "b": 21}
                for i in range(6)
            ]
            with TemporaryDirectory() as root:
                dev = dtype == torch.float32
                s = reports(
                    model,
                    rows,
                    (3, 8),
                    P(root),
                    dev,
                    256 if dev and kind == "qwen3" else 64,
                )
                summary[kind + str(dtype)] = s
                print(kind, dtype, s, flush=True)
                if not dev and kind == "qwen3":
                    grid(model, (3, 8), P(root))
    if real:
        model, rows = local_data()
        with TemporaryDirectory() as root:
            dims = (model.config.num_hidden_layers, model.config.num_attention_heads)
            summary["engineering_only"] = reports(model, rows, dims, P(root), False)
            print(
                "Cached engineering checkpoint", summary["engineering_only"], flush=True
            )
    return summary


if __name__ == "__main__":
    a = main("--real" in sys.argv)
    if "--output" in sys.argv:
        P(sys.argv[sys.argv.index("--output") + 1]).write_text(json.dumps(a, indent=2))
