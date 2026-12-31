import numpy as np
import torch
from engines import Engine, layout, prep
from nnsight import NNsight
from verify_tiny import tiny

torch.manual_seed(143)
torch.set_num_threads(1)
with torch.no_grad():
    for kind in ("phi", "qwen3", "smollm3", "gpt_neox"):
        m = tiny(kind)
        tracer = NNsight(layout(m)[0])
        c = prep(m, {"x": [6, 8, 9, 7], "d": [6, 2, 9, 4], "a": 3, "b": 4})
        bank = np.array([[0] * 6, [1] * 6, [1, 0, 0, 1, 1, 0]], dtype=bool)
        for method, b in [
            ("native", 1),
            ("nnsight", 2),
            ("nnsight_skip", 1),
            ("replay", 2),
        ]:
            e = Engine(c, method, b, tracer=tracer)
            scores = e.run(bank, True)
            e.close()
            if method == "native":
                reference = scores
            torch.testing.assert_close(scores, reference, atol=1e-4, rtol=0)
            print(kind, method, float((scores - reference).abs().max()))
