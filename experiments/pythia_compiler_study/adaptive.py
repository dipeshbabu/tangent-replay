"""Selection-preserving rejection for sums of nonnegative prompt losses."""
from __future__ import annotations

import operator

import numpy as np


def select_exact(records, masks, targets, evaluate_prompt, chunk=64):
    """Select the lowest original index attaining the minimum squared loss.

    Losses use an ordered NumPy float64 sum in the original prompt order.
    Every callback returns one finite contrast per requested mask. Missing
    contrasts remain NaN, and rejected partial losses remain lower bounds.
    Signed contrasts and targets are valid inputs.
    """
    try:
        chunk = operator.index(chunk)
    except TypeError as error:
        raise ValueError("The candidate chunk size must be a positive integer.") from error
    if chunk < 1:
        raise ValueError("The candidate chunk size must be a positive integer.")
    records = tuple(records)
    bank = np.asarray(masks)
    if not records or bank.ndim != 2 or len(bank) == 0:
        raise ValueError("At least one discovery prompt and a two-dimensional candidate bank are required.")
    if bank.dtype != np.bool_:
        if (not np.issubdtype(bank.dtype, np.number) or np.iscomplexobj(bank)
                or not np.isfinite(bank).all() or not np.all((bank == 0) | (bank == 1))):
            raise ValueError("Candidate masks must contain finite binary inclusion bits.")
        bank = bank.astype(bool)
    target_input = np.asarray(targets)
    if np.iscomplexobj(target_input):
        raise ValueError("Targets must be finite real contrasts.")
    targets = np.asarray(target_input, dtype=np.float64)
    if targets.shape != (len(records),) or not np.isfinite(targets).all():
        raise ValueError("There must be one finite target contrast per discovery prompt.")
    if not callable(evaluate_prompt):
        raise TypeError("A prompt evaluator is required.")

    prompt_count, candidate_count = len(records), len(bank)
    raw = np.full((prompt_count, candidate_count), np.nan, dtype=np.float64)
    partial = np.zeros(candidate_count, dtype=np.float64)
    counts = np.zeros(candidate_count, dtype=np.int64)
    rejected = np.zeros(candidate_count, dtype=bool)
    rejection_incumbents = np.full(candidate_count, np.nan, dtype=np.float64)
    evaluations = 0

    def evaluate(prompt, indices):
        nonlocal evaluations
        returned = np.asarray(evaluate_prompt(prompt, bank[indices]))
        if np.iscomplexobj(returned):
            raise ValueError("The evaluator must return finite real contrasts.")
        values = np.asarray(returned, dtype=np.float64)
        if values.shape != (len(indices),) or not np.isfinite(values).all():
            raise ValueError("The evaluator must return one finite contrast per requested candidate.")
        raw[prompt, indices] = values
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                losses = np.square(values - targets[prompt])
                partial[indices] += losses
        except FloatingPointError as error:
            raise ArithmeticError("The squared-error objective overflowed NumPy float64.") from error
        counts[indices] += 1
        evaluations += len(indices)

    # The first complete candidate establishes a valid incumbent before any rejection.
    first = np.asarray([0], dtype=np.int64)
    for prompt in range(prompt_count):
        evaluate(prompt, first)
    incumbent_index = 0
    incumbent_loss = partial[0]

    for start in range(1, candidate_count, chunk):
        active = np.arange(start, min(start + chunk, candidate_count), dtype=np.int64)
        for prompt in range(prompt_count):
            if not len(active):
                break
            evaluate(prompt, active)
            if prompt == prompt_count - 1:
                for index in active:
                    loss = partial[index]
                    if loss < incumbent_loss or (loss == incumbent_loss and index < incumbent_index):
                        incumbent_index, incumbent_loss = int(index), loss
            else:
                eliminated = partial[active] > incumbent_loss
                indices = active[eliminated]
                rejected[indices] = True
                rejection_incumbents[indices] = incumbent_loss
                active = active[~eliminated]

    fully_evaluated = counts == prompt_count
    decided = int(np.count_nonzero(fully_evaluated | rejected))
    if decided != candidate_count:
        raise RuntimeError("The adaptive evaluator left an undecided candidate.")
    full_losses = np.full(candidate_count, np.nan, dtype=np.float64)
    full_losses[fully_evaluated] = partial[fully_evaluated]
    return {
        "selected_index": incumbent_index,
        "selected_total_loss": float(incumbent_loss),
        "discovery_contrasts": raw,
        "partial_losses": partial,
        "fully_evaluated_total_losses": full_losses,
        "completed_prompt_counts": counts,
        "rejected_flags": rejected,
        "rejection_incumbents": rejection_incumbents,
        "total_candidate_prompt_evaluations": int(evaluations),
        "candidates_decided": decided,
        "loss_accumulation": "Ordered NumPy float64 sum in original prompt order",
        "rejection_rule": "Partial loss strictly exceeds a fully evaluated incumbent loss",
        "tie_rule": "Lowest original candidate index",
    }
