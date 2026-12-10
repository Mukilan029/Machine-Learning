import unittest
from compare_iris import compare


class ComparisonTests(unittest.TestCase):
    def test_held_out_predictions_cover_every_flower(self):
        results = list(compare())
        self.assertEqual(len(results), 2)
        for name, score, counts in results:
            with self.subTest(model=name):
                self.assertEqual(counts.sum(axis=1).tolist(), [50, 50, 50])
                self.assertAlmostEqual(score, counts.trace() / 150)

    def test_reproducible_folds(self):
        def run():
            return [(name, matrix.tolist()) for name, _, matrix in compare(seed=7)]
        self.assertEqual(run(), run())
