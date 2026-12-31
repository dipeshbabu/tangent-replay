"""Separate profiler-only requests. Never use these clocks as paired timings."""

import json
import traceback

import torch
from work import release, request, seed


def profile_once(folder, model, tracer, pair, group):
    for name, arm in pair.items():
        try:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profile:
                _, meta = request(
                    model,
                    tracer,
                    arm,
                    group["discovery"][:2],
                    64,
                    0.2,
                    seed("profile"),
                    rank_count=2,
                )
            ops = profile.key_averages()
            result = {
                "meta": meta,
                "profiled_only": True,
                "events": [
                    [
                        str(x.key),
                        int(x.count),
                        float(x.self_cpu_time_total),
                        float(x.self_device_time_total),
                    ]
                    for x in ops
                ],
            }
        except (RuntimeError, ValueError, AttributeError, AssertionError):
            result = {"profiled_only": True, "error": traceback.format_exc()}
        release(True)
        (folder / f"profiler-{name}.json").write_text(
            json.dumps(result), encoding="utf8"
        )
