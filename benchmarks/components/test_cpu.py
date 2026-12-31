"""Random CPU-only fixture. No GPU timings, official assignments or checkpoint access."""

import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from audit import load, run_audit
from design import LAYOUT, check
from pilot import tiny
from run_cases import experiment


def main():
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    torch.set_num_threads(1)
    torch.manual_seed(9137)
    for kind in ("qwen3", "llama"):
        with tempfile.TemporaryDirectory() as temp:
            LAYOUT[kind] = (3, 8)
            choice = {"batch": "eager8", "replay": "replay32", "delta": 0.001}

            def pair(i):
                return {
                    "x": [i + 1, 15, 24, 42, 19],
                    "d": [i + 1, 30, 24, 42, 19],
                    "a": 70,
                    "b": 60,
                    "id": str(i),
                }

            g = {
                "id": "local-03",
                "task": "local",
                "dev": False,
                "discovery": [pair(0), pair(1)],
                "test": [pair(i) for i in range(2, 6)],
            }
            for prec in ("float32", "bfloat16"):
                path = Path(temp) / (kind + "-" + prec)
                path.mkdir()
                m = tiny(kind, getattr(torch, prec))
                a = experiment(m, kind, prec, g, choice, path, lambda: None)
                b = run_audit(path / g["id"], kind, g, choice, cpu_only=True)
                check(a == b and a["arms"]["replay"]["bank_ok"], "CPU audit")
                f = path / g["id"] / "bank.npz"
                if prec == "float32":
                    frozen = load(f)["masks"]
                else:
                    check(np.array_equal(load(f)["masks"], frozen), "unpaired bank")
                print(
                    kind,
                    prec,
                    "verified",
                    len(a["arms"]),
                    len(a["causal"]["units"]),
                    flush=True,
                )
                original = f.read_bytes()
                f.write_bytes(b"corrupt test file")
                try:
                    run_audit(path / g["id"], kind, g, choice, cpu_only=True)
                except ValueError:
                    pass
                else:
                    raise ValueError("tampered input accepted")
                finally:
                    f.write_bytes(original)
    check(not torch.cuda.is_initialized(), "device")
    print("OK")


if __name__ == "__main__":
    main()
