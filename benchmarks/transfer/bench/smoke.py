"""Run a full local dry run and verify that tampering fails."""

import tempfile
from pathlib import Path

import numpy as np
import torch
from audit import check
from campaign import (
    Arm,
    boundary,
    evaluate,
    features,
    policy_fit,
    predict,
    read_case,
    variants,
)
from engines import layout
from nnsight import NNsight
from verify_tiny import tiny

if __name__ == "__main__":
    torch.manual_seed(214)
    torch.set_num_threads(1)
    with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
        for k in ("qwen3", "phi", "smollm3", "gpt_neox"):
            m = tiny(k)
            tracer = NNsight(layout(m)[0])
            path = Path(tmp) / k
            path.mkdir()
            rows = [
                {"x": [6, 4, 7, 5, 8], "d": [6, 4, 10, 5, 8], "a": 3, "b": 4},
                {"x": [6, 4, 5, 7], "d": [6, 4, 5, 3], "a": 4, "b": 3},
            ]
            g = {"discovery": rows, "selection": rows, "test": rows}
            boundary(m, g, path)
            arms = variants(Arm("replay", 5, False))
            arms.update(native=Arm("native", 1, False), sight=Arm("nnsight", 4, False))
            r = evaluate(
                m, tracer, path / "fixed", arms, g, 744, n=16, density=0.5, test_size=1
            )
            check(all(a["qualified"] for a in r), "Ablation disagrees")
            r = evaluate(
                m,
                tracer,
                path / "time",
                {"native": arms["native"], "full": arms["full"]},
                g,
                487,
                n=16,
                density=0.5,
                rerank=2,
                deadline=90,
                test_size=2,
            )
            check(all(a["qualified"] for a in r), "Timed request disagrees")
            z = path / "fixed" / "arm-0.npz"
            with np.load(z, allow_pickle=False) as data:
                d = dict(data)
            d["winner"] = (int(d["winner"]) + 1) % 16
            np.savez(z, **d)
            try:
                read_case(path / "fixed")
            except ValueError as e:
                check("selected mask mismatch" in str(e), "Wrong error")
            else:
                raise AssertionError("Tampered result accepted")
            print("PASS", k, len(r))
        f = features(m, (32, 128, 0.2, 0.5))
        for ratio, answer in [(1.0, "replay"), (-1.0, "native")]:
            trained = policy_fit(
                [{"qualified": True, "log_ratio": ratio, "features": f}] * 15
            )
            check(predict(trained, f) == answer, "Regressor orientation")
