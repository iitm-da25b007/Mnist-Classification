import unittest
import numpy as np
import pandas as pd
from src.hierarchical_svm import HierarchicalMultiClassSVM


class TestPublicHierarchicalSVM(unittest.TestCase):

    def setUp(self):
        self.feature_cols = [f"{r+1}X{c+1}" for r in range(28) for c in range(28)]

        # Synthetic multi-class dataset with 10 classes
        X_dummy = np.random.uniform(0, 255, (20, 784))
        X_dummy[0, 0] = np.nan

        self.train_df = pd.DataFrame(X_dummy, columns=self.feature_cols)
        self.train_df["label"] = list(range(10)) + list(range(10))

    def test_tree_construction_and_fitting(self):
        """Verify root node classes and initialization."""
        model = HierarchicalMultiClassSVM(epochs=10).fit(self.train_df)

        self.assertTrue(model.is_fitted)
        self.assertEqual(model.root.classes, set(range(10)))
        self.assertFalse(model.root.is_leaf)

    def test_multiclass_prediction_shape(self):
        """Verify model returns predictions covering full label space."""
        model = HierarchicalMultiClassSVM(epochs=10).fit(self.train_df)
        preds = model.predict(self.train_df)

        self.assertEqual(preds.shape, (20,))
        self.assertTrue(set(preds).issubset(set(range(10))))

    def test_evaluation_metrics_structure(self):
        """Verify macro evaluation metrics dictionary."""
        model = HierarchicalMultiClassSVM(epochs=5).fit(self.train_df)
        metrics = model.evaluate(self.train_df)

        required_keys = {"accuracy", "macro_precision", "macro_recall", "macro_f1_score"}
        self.assertEqual(required_keys, set(metrics.keys()))
        self.assertGreaterEqual(metrics["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()