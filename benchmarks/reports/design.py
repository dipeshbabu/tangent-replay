"""Deterministic protocol. All confirmation data and model profiles are preassigned."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 256
TOL = 1e-4
LAYOUT = {"Qwen3-1.7B-Base": (28, 16), "SmolLM2-1.7B": (24, 32)}


def check(x, msg):
    if not x:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, record):
    temp = p.with_suffix(p.suffix + ".tmp")
    with temp.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temp, p)


def seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16)


def rank(v, t):
    return np.argsort(np.square(v.astype(float) - t[:, None]).mean(0), kind="stable")


def priority(mask, dims, group, j):
    # Preservation of layer bands and component type, including the empty set.
    L, H = dims
    x = mask.reshape(L, H + 1)
    out = np.zeros_like(x)
    rng = np.random.default_rng(seed("control", group, j))
    for layers in np.array_split(np.arange(L), 4):
        for col in (np.arange(H), [H]):
            grid = np.ix_(layers, col)
            slots = x[grid]
            scores = rng.random(slots.shape)
            if mask.sum() == 1 and slots.sum() == 1 and slots.size > 1:
                scores[slots] = np.inf
            y = np.zeros_like(slots)
            y.flat[np.argsort(scores.ravel())[: slots.sum()]] = True
            out[grid] = y
    return out.ravel()
