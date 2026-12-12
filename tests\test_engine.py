import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from classforge.engine import BinaryLogisticModel, evaluate, fit, read_labeled_csv


class ClassForgeTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[0.0, 1.0], [0.2, 0.8], [0.1, 0.2],
                     [1.0, 0.1], [0.8, 0.2], [0.9, 0.0]]
        self.labels = ["no", "no", "no", "yes", "yes", "yes"]

    def test_learns_separable_binary_data(self):
        model = fit(self.rows, self.labels, ["signal", "constant-ish"])
        self.assertEqual(model.predict([1.1, 0.0]), "yes")
        self.assertEqual(model.predict([0.0, 1.0]), "no")
        self.assertGreater(model.probability([1.1, 0.0]), 0.5)

    def test_model_json_round_trip_and_metrics(self):
        model = fit(self.rows, self.labels, ["x", "y"])
        restored = BinaryLogisticModel.from_json(model.to_json())
        self.assertEqual(restored, model)
        self.assertEqual(evaluate(restored, self.rows, self.labels)["accuracy"], 1.0)

    def test_rejects_non_binary_or_bad_dimensions(self):
        with self.assertRaises(ValueError):
            fit([[1.0]], ["only"], ["x"])
        with self.assertRaises(ValueError):
            fit([[1.0], [2.0]], ["a", "b"], ["x", "y"])

    def test_reader_respects_model_feature_order(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "rows.csv"
            path.write_text("second,first,label\n2,1,no\n4,3,yes\n", encoding="utf-8")
            rows, labels, names = read_labeled_csv(path, "label", ("first", "second"))
        self.assertEqual(names, ("first", "second"))
        self.assertEqual(rows, [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(labels, ["no", "yes"])


if __name__ == "__main__":
    unittest.main()
