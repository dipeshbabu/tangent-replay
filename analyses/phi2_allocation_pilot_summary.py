"""Summarize the discovery-allocation pilot from its saved groups.

The 90-second mask counts are estimates from measured chunk times. No search in
this pilot ran against a deadline.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.phi2_allocation_pilot_protocol import (
    ARMS, CAPS, CHUNK, COMMON_MASKS, GRID, RANKINGS, TIMING_MASKS, balanced, compare_batched,
)

DRAWS = 20000
SEED = 271206
# Agreed before any run. Below this gain, a timed confirmation is not worth its cost.
WORTHWHILE_GAIN = 0.03


def check_batches(summary, arrays):
    """Recompute each batched error and winner from the saved scores."""
    for size, row in summary["batched_nnsight"].items():
        again = compare_batched(arrays[f"batched_{size}"], arrays["values"][0], arrays["targets"])
        if any(row[key] != value for key, value in again.items()):
            raise ValueError(f"Group {summary['group']} batch {size} differs from its saved scores.")


def load(folder):
    groups = []
    for path in sorted(folder.glob("group-*.json")):
        summary = json.loads(path.read_bytes())
        with np.load(path.with_suffix(".npz")) as arrays:
            check_batches(summary, arrays)
            groups.append((summary, {k: arrays[k] for k in ("agree", "correct", "log_prob", "full_correct")}))
    if not groups:
        raise ValueError(f"No finished groups in {folder}.")
    return groups


def per_template(groups, metric, **wanted):
    """Return each template's held-out mean for one pick, or None if any group lacks it."""
    values = {}
    for summary, arrays in groups:
        pick = next((p for p in summary["picks"] if all(p[k] == v for k, v in wanted.items())), None)
        if pick is None or pick["index"] is None:
            return None
        values.setdefault(summary["template"], []).append(arrays[metric][pick["circuit"]].mean())
    return {template: float(np.mean(values[template])) for template in sorted(values)}


def compare(first, second, by_template=False):
    """Return the mean paired difference with a 95% bootstrap interval over templates."""
    if first is None or second is None:
        return None
    changes = {template: first[template] - second[template] for template in first}
    difference = np.asarray(list(changes.values()))
    draws = np.random.default_rng(SEED).integers(len(difference), size=(DRAWS, len(difference)))
    low, high = np.quantile(difference[draws].mean(axis=1), (0.025, 0.975))
    result = {"mean": float(difference.mean()), "low": float(low), "high": float(high)}
    return {**result, "by_template": changes} if by_template else result


def summarize_batches(summaries):
    """Compare batched NNsight with Replay on the same masks. ``speedup`` above one favors batching."""
    rows = {}
    for size in summaries[0]["batched_nnsight"]:
        cells = [s["batched_nnsight"][size] for s in summaries]
        rows[size] = {
            "mask_ms": 1e3 * float(np.mean([c["mask"] for c in cells])),
            "preparation_seconds": float(np.mean([c["preparation"] for c in cells])),
            "speedup": float(np.mean([c["replay_mask"] / c["mask"] for c in cells])),
            "max_error": max(c["max_error"] for c in cells),
            "groups_with_same_choice": sum(c["same_choice"] for c in cells),
            "worst_exact_winner_rank": max(c["exact_winner_rank"] for c in cells)}
    return rows


def summarize(groups):
    """Summarize groups that passed the numerical checks.

    ``worth_confirming`` stays None unless all 20 groups passed, two for each
    template, and the deadline rather than a scoring cap limited both primary splits.
    """
    excluded = [s["group"] for s, _ in groups if not s["qualified"]]
    groups = [(s, arrays) for s, arrays in groups if s["qualified"]]
    numbers = [s["group"] for s, _ in groups]
    if len(set(numbers)) != len(numbers):
        raise ValueError("A group appears more than once.")
    if not groups:
        raise ValueError("No group passed the numerical checks.")

    def mean(metric, **wanted):
        values = per_template(groups, metric, **wanted)
        return None if values is None else float(np.mean(list(values.values())))

    def agree(kind, ranking, prompts, **more):
        return per_template(groups, "agree", kind=kind, ranking=ranking, prompts=prompts, **more)

    splits = []
    for kind in ARMS:
        for ranking in RANKINGS:
            for prompts in CAPS:
                wanted = {"kind": kind, "ranking": ranking, "prompts": prompts}
                picks = [next(p for p in s["picks"] if all(p[k] == v for k, v in wanted.items())) for s, _ in groups]
                splits.append({**wanted, "estimated_masks": float(np.mean([p["masks"] for p in picks])),
                               "capped_groups": sum(p["capped"] for p in picks),
                               **{m: mean(m, **wanted) for m in ("agree", "correct", "log_prob")}})
    grid = [{"ranking": r, "prompts": k, "masks": n,
             "agree": mean("agree", kind="grid", ranking=r, prompts=k, masks=n)}
            for r in RANKINGS for k, cap in CAPS.items() for n in GRID if n <= cap]
    summaries = [s for s, _ in groups]
    primary = compare(agree("replay", 8, 8), agree("replay", 2, 2), by_template=True)
    complete = not excluded and balanced(s["template"] for s in summaries)
    base = agree("grid", 2, 2, masks=COMMON_MASKS)
    capped = sorted({s["group"] for s in summaries for p in s["picks"]
                     if p["kind"] == "replay" and (p["ranking"], p["prompts"]) in ((2, 2), (8, 8)) and p["capped"]})
    return {
        "groups": len(groups), "complete": complete, "excluded_groups": excluded, "primary_capped_groups": capped,
        "full_model_accuracy": float(np.mean([a["full_correct"].mean() for _, a in groups])),
        "primary_replay_8_prompts_minus_2": primary,
        "worth_confirming": None if not complete or capped or primary is None else primary["mean"] >= WORTHWHILE_GAIN,
        "same_split_replay_minus_nnsight": {
            f"rank{r}_prompts{k}": compare(agree("replay", r, k), agree("nnsight", r, k))
            for r in RANKINGS for k in CAPS},
        "search_minus_top_ranked_mask": {
            f"rank{r}_prompts{k}": compare(agree("replay", r, k), agree("grid", r, k, masks=1))
            for r in RANKINGS for k in CAPS},
        f"better_ranking_only_at_{COMMON_MASKS}_masks": compare(agree("grid", 8, 2, masks=COMMON_MASKS), base),
        f"better_scoring_only_at_{COMMON_MASKS}_masks": compare(agree("grid", 2, 8, masks=COMMON_MASKS), base),
        "mask_ms": {arm: 1e3 / CHUNK * float(np.mean([
            bank[1:TIMING_MASKS // CHUNK] for s in summaries for prompt in s["chunk_seconds"][arm] for bank in prompt]))
            for arm in ARMS},
        "batched_nnsight": summarize_batches(summaries),
        "attention_skipped": {d: float(np.mean([s["attention_skipped"][d] for s in summaries]))
                              for d in summaries[0]["attention_skipped"]},
        "splits": splits, "grid": grid,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(load(parser.parse_args().folder)), indent=2))


if __name__ == "__main__":
    main()
