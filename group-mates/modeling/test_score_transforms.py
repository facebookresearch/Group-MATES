import unittest

from score_transforms import transform_scores_batched


class ScoreTransformTest(unittest.TestCase):
    def test_recovers_marginal_scores_in_every_rollout(self):
        cumulative = [[-3, -2, 0], [2, -1, 4, 4, -2]]
        self.assertEqual(
            transform_scores_batched({"scores": cumulative})["scores"],
            [[-3, 1, 2], [2, -3, 5, 0, -6]],
        )

    def test_output_reconstructs_cumulative_scores(self):
        rows = [[1.5, -0.25, 3.0, 2.75], [0, 1, 1, -2]]
        for original, changes in zip(
            rows, transform_scores_batched({"scores": rows})["scores"]
        ):
            total = 0
            for cumulative, change in zip(original, changes):
                total += change
                self.assertAlmostEqual(total, cumulative)

    def test_preserves_empty_and_singleton_rows_without_mutation(self):
        rows = [[], [7], [4, 3, 6]]
        result = transform_scores_batched({"scores": rows})["scores"]
        self.assertEqual(result, [[], [7], [4, -1, 3]])
        self.assertEqual(rows, [[], [7], [4, 3, 6]])
        for before, after in zip(rows, result):
            self.assertIsNot(before, after)


if __name__ == "__main__":
    unittest.main()
