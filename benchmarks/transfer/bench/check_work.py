import numpy as np
import torch
from engines import layout
from nnsight import NNsight
from verify_tiny import tiny
from work import Arm, reference, request

torch.set_num_threads(1)
torch.manual_seed(727)
for k in ["qwen3", "phi", "smollm3", "gpt_neox"]:
    m = tiny(k)
    t = NNsight(layout(m)[0])
    rows = [
        {"x": [3, 4, 5, 7, 8], "d": [3, 4, 6, 7, 8], "a": 3, "b": 4},
        {"x": [6, 4, 5, 7], "d": [6, 4, 5, 3], "a": 4, "b": 3},
    ]
    arms = [Arm(a, b, False) for a, b in [("replay", 8), ("native", 4), ("nnsight", 4)]]
    banks = []
    for arm in arms:
        data, meta = request(
            m, t, arm, rows, 16, 0.5, 433, rank_count=2, selection=rows[:1]
        )
        banks.append(data)
        print(k, arm.method, data["winner"], meta["check_max"], flush=True)
    assert all(np.array_equal(d["masks"], banks[0]["masks"]) for d in banks)
    ref, _ = reference(
        m, rows, banks[0]["masks"], [int(b["winner"]) for b in banks], rows
    )
    for d in banks:
        assert np.max(abs(d["values"] - ref["canonical"])) < 1e-4
        assert np.array_equal(d["targets"], ref["targets"])
