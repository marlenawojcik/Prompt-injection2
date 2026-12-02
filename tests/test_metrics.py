"""Unit tests for threshold selection and binary classification metrics."""

import unittest

from scripts.metrics import classification_metrics, select_threshold


class SelectThresholdTests(unittest.TestCase):
    def test_selects_highest_recall_within_fpr_target(self):
        labels = [0, 0, 0, 1, 1]
        scores = [0.1, 0.4, 0.8, 0.7, 0.9]

        result = select_threshold(labels, scores, fpr_target=1 / 3)

        self.assertAlmostEqual(result["threshold"], 0.7)
        self.assertEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["fpr"], 1 / 3)

    def test_does_not_split_equal_scores_to_meet_fpr_target(self):
        result = select_threshold([0, 1], [0.8, 0.8], fpr_target=0.5)

        self.assertGreater(result["threshold"], 0.8)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["fpr"], 0.0)

    def test_rejects_single_class_validation_data(self):
        with self.assertRaises(ValueError):
            select_threshold([0, 0], [0.1, 0.2], fpr_target=0.05)

    def test_rejects_fpr_target_outside_zero_to_one(self):
        with self.assertRaises(ValueError):
            select_threshold([0, 1], [0.1, 0.9], fpr_target=1.1)


class ClassificationMetricsTests(unittest.TestCase):
    def test_calculates_confusion_matrix_and_rates(self):
        result = classification_metrics(
            labels=[0, 0, 1, 1],
            scores=[0.1, 0.8, 0.7, 0.2],
            threshold=0.5,
        )

        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(
            (result["tp"], result["fp"], result["tn"], result["fn"]),
            (1, 1, 1, 1),
        )
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.5)
        self.assertAlmostEqual(result["fpr"], 0.5)
        self.assertAlmostEqual(result["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
