"""CPU fake-evaluator checks for exact adaptive candidate selection."""
import unittest

import numpy as np

from experiments.pythia_compiler_study.adaptive import select_exact


def masks_for(count):
    width = max(1, (count - 1).bit_length())
    return ((np.arange(count)[:, None] >> np.arange(width)) & 1).astype(bool)


def ordered_full_losses(table, targets):
    losses = np.zeros(table.shape[1], dtype=np.float64)
    for prompt in range(len(targets)):
        losses += np.square(table[prompt].astype(np.float64) - np.float64(targets[prompt]))
    return losses


class FakeEvaluator:
    def __init__(self, masks, table):
        self.lookup = {mask.tobytes(): index for index, mask in enumerate(masks)}
        self.table = np.asarray(table, dtype=np.float64)
        self.visited = np.zeros(self.table.shape, dtype=np.int64)

    def __call__(self, prompt, subset):
        indices = [self.lookup[mask.tobytes()] for mask in subset]
        self.visited[prompt, indices] += 1
        return self.table[prompt, indices]


class AdaptiveSelectionTests(unittest.TestCase):
    def run_case(self, table, targets, chunk=64, order=None):
        table = np.asarray(table, dtype=np.float64)
        masks = masks_for(table.shape[1])
        if order is not None:
            masks, table = masks[order], table[:, order]
        evaluator = FakeEvaluator(masks, table)
        result = select_exact(list(range(len(targets))), masks, targets, evaluator, chunk=chunk)
        complete = ordered_full_losses(table, targets)
        expected = int(np.argmin(complete))
        self.assertEqual(result["selected_index"], expected)
        self.assertEqual(result["selected_total_loss"], complete[expected])
        self.assertEqual(result["candidates_decided"], table.shape[1])
        self.assertEqual(result["total_candidate_prompt_evaluations"], int(evaluator.visited.sum()))
        self.assertLessEqual(result["total_candidate_prompt_evaluations"], table.size)
        np.testing.assert_array_equal(result["completed_prompt_counts"], evaluator.visited.sum(axis=0))
        self.assertTrue(np.all(evaluator.visited <= 1))
        np.testing.assert_array_equal(np.isnan(result["discovery_contrasts"]), evaluator.visited == 0)
        np.testing.assert_array_equal(result["discovery_contrasts"][evaluator.visited == 1],
                                      table[evaluator.visited == 1])
        rejected = result["rejected_flags"]
        self.assertTrue(np.all(result["partial_losses"][rejected] > result["rejection_incumbents"][rejected]))
        self.assertTrue(np.isnan(result["fully_evaluated_total_losses"][rejected]).all())
        self.assertTrue(np.isnan(result["rejection_incumbents"][~rejected]).all())
        for index, count in enumerate(result["completed_prompt_counts"]):
            accumulated = np.float64(0)
            for prompt in range(count):
                accumulated += np.square(np.float64(table[prompt, index]) - np.float64(targets[prompt]))
            self.assertEqual(result["partial_losses"][index], accumulated)
        return result

    def test_exact_selection_across_prompt_counts_banks_and_chunks(self):
        rng = np.random.default_rng(761118)
        for prompts in (1, 2, 5, 9):
            for candidates in (1, 2, 7, 31):
                table = rng.integers(-5, 6, size=(prompts, candidates))
                targets = rng.integers(-3, 4, size=prompts)
                for chunk in (1, 2, 8, 64):
                    with self.subTest(prompts=prompts, candidates=candidates, chunk=chunk):
                        self.run_case(table, targets, chunk)

    def test_strict_rejection_preserves_ties(self):
        result = self.run_case([[1, 1, -1, 2], [0, 0, 0, 0]], [0, 0], chunk=3)
        self.assertEqual(result["selected_index"], 0)
        self.assertFalse(result["rejected_flags"][1])
        self.assertFalse(result["rejected_flags"][2])
        self.assertTrue(result["rejected_flags"][3])
        self.assertEqual(result["completed_prompt_counts"][3], 1)

    def test_zero_incumbent_rejects_only_positive_partial_losses(self):
        result = self.run_case([[0, 1, 0, 0], [0, 100, 0, 3], [0, 100, 0, 4]], [0, 0, 0])
        self.assertEqual(result["selected_total_loss"], 0)
        self.assertEqual(result["total_candidate_prompt_evaluations"], 9)
        np.testing.assert_array_equal(result["completed_prompt_counts"], [3, 1, 3, 2])

    def test_rejection_records_the_current_improved_incumbent(self):
        result = self.run_case([[3, 1, 2, 0], [0, 0, 0, 0]], [0, 0], chunk=1)
        self.assertEqual(result["selected_index"], 3)
        self.assertTrue(result["rejected_flags"][2])
        self.assertEqual(result["rejection_incumbents"][2], 1)

    def test_signed_contrasts_targets_and_original_mask_order(self):
        table = [[-2, -2, 3, -4], [-3, -3, -1, 0], [1, 1, -2, 4]]
        for order in (np.asarray([0, 1, 2, 3]), np.asarray([1, 3, 0, 2]), np.asarray([3, 2, 1, 0])):
            self.run_case(table, [-2, -3, 1], chunk=2, order=order)

    def test_float64_objective_uses_the_same_order_as_the_full_reference(self):
        table = np.ones((17, 3), dtype=np.float64)
        table[0] = 1e8
        table[1:, 1] = 0
        table[1:, 2] = 2
        result = self.run_case(table, np.zeros(17), chunk=2)
        self.assertEqual(result["selected_index"], 0)

    def test_invalid_inputs_are_rejected_before_evaluation(self):
        def unused(*args):
            self.fail("Invalid inputs must be rejected before invoking the evaluator.")
        for chunk in (0, -1, 1.5):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                select_exact([0], [[True]], [0], unused, chunk=chunk)
        for targets in ([np.nan], [np.inf], [-np.inf], [1 + 2j], []):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                select_exact([0], [[True]], targets, unused)
        with self.assertRaises(ValueError):
            select_exact([], [[True]], [], unused)
        with self.assertRaises(ValueError):
            select_exact([0], np.empty((0, 1)), [0], unused)
        for masks in ([[-1]], [[np.nan]], [[np.inf]], [[2]], [[1 + 0j]]):
            with self.subTest(masks=masks), self.assertRaises(ValueError):
                select_exact([0], masks, [0], unused)

    def test_nonfinite_or_malformed_evaluator_outputs_fail_explicitly(self):
        for output in ([np.nan], [np.inf], [-np.inf], [1 + 2j], [], [[0]]):
            with self.subTest(output=output), self.assertRaises(ValueError):
                select_exact([0], [[True]], [0], lambda *args: output)
        with self.assertRaises(ArithmeticError):
            select_exact([0], [[True]], [1e308], lambda *args: np.asarray([-1e308]))


if __name__ == "__main__":
    unittest.main()
