"""Native interventions measured only after the competing masks have been locked."""

import numpy as np
import torch

from design import SHAMS, check, interventions, rank
from engines import layout, prep
from work import Arm, clean, cpu, native, now, release


@torch.no_grad()
def outcomes(model, row, masks):
    # Avoid retaining an entire mask-by-vocabulary matrix on the device.
    engine = Arm("native", 1, model.device.type == "cuda").start(prep(model, row))
    values = []
    tokens = []
    pairs = []
    try:
        for i in range(0, len(masks), 16):
            y = engine.run(masks[i : i + 16], full=True).float()
            check(bool(torch.isfinite(y).all()), "nonfinite output")
            pair = y[:, [row["a"], row["b"]]]
            pairs.append(cpu(pair))
            values.append(cpu(pair[:, 0] - pair[:, 1]))
            tokens.append(y.argmax(-1).cpu().numpy())
    finally:
        engine.close()
    return np.concatenate(values), np.concatenate(tokens), np.concatenate(pairs)


@torch.no_grad()
def measure(model, group, bank, orders, shams=SHAMS):
    cuda = model.device.type == "cuda"
    release(cuda)
    start = now(cuda)
    dims = (len(layout(model)[0].layers), model.config.num_attention_heads)
    interventions_bank, meta = interventions(bank, orders, dims, group["id"], shams)
    full = []
    pairs = []
    predictions = []
    scores = []
    native_checks = []
    for row in group["test"]:
        y = clean(model, row)
        full.append((int(y.argmax()), float(y[row["a"]]), float(y[row["b"]])))
        v, p, z = outcomes(model, row, interventions_bank)
        # Check the extremes and a selected set with independent, eager single forwards.
        probe = np.unique(
            [
                meta["full"],
                meta["donor"],
                meta["sets"]["reference"]["real"][0],
                meta["sets"]["reference"]["real"][1],
            ]
        )
        eager = native(model, row, interventions_bank[probe], full=True)
        err = float(np.max(abs(eager[:, [row["a"], row["b"]]] - z[probe])))
        check(
            err <= 1e-4 and np.array_equal(eager.argmax(-1), p[probe]),
            "native anchor drift",
        )
        native_checks.append(err)
        pairs.append(z)
        scores.append(v)
        predictions.append(p)
    del y
    release(cuda)
    data = {
        "interventions": interventions_bank,
        "full": np.asarray(full),
        "answer_logits": np.stack(pairs),
        "contrasts": np.stack(scores),
        "predictions": np.stack(predictions),
        "eager_error": np.array(native_checks),
    }
    return data, meta, now(cuda) - start


def ranking_from(arm):
    if "shortlist" in arm:
        return arm["shortlist"][rank(arm["rescored"], arm["targets"])]
    return rank(arm["values"], arm["targets"])
