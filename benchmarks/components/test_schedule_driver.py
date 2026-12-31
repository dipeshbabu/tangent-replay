"""CPU-only execution of every scheduling branch with synthetic zero contrasts."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from report import scheduler
from schedule import execute
from design import LAYOUT


def fake(model, rule, unused, rows, bank, route):
    method = route()
    vals = np.zeros((1, 64))
    return (
        method,
        dict(
            targets=np.zeros(1),
            masks=bank,
            winner=0,
            values=vals,
            chosen_vectors=np.zeros((1, 3)),
        ),
        dict(
            checked=1,
            masks=64,
            seconds=1.0,
            peak_reserved=900,
            peak_allocated=1,
            restoration=0,
        ),
    )


def native(model, row, bank, graph=False, full=False):
    return np.zeros((len(bank), 3)) if full else np.zeros(len(bank))


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as b,
        patch("run_cases.timed", fake),
        patch("work.native", native),
        patch("work.release"),
        patch("work.target", return_value=0.0),
        patch.object(torch.cuda, "mem_get_info", return_value=(20 * 2**30, 24 * 2**30)),
        patch.object(torch.cuda, "memory_reserved", return_value=0),
    ):
        for m in LAYOUT:
            d = Path(b) / m
            d.mkdir()
            execute(None, m, d, lambda: None)
            s = scheduler(d, m)
            assert all(x["qualified"] == 24 for x in s.values()) and len(s) == 4
            print(m, "qualified simulated policies", len(s))
