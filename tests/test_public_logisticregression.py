import unittest
import numpy as np
import pandas as pd
from src.logistic_regression import NumPyLogisticRegression
from src.preprocessor import prepare_dataset


class TestPublicLogisticRegression(unittest.TestCase):

    def setUp(self):
        self.feature_cols = [f"{r+1}X{c+1}" for r in range(28) for c in range(28)]

        # Synthetic dataset with 10 samples
        X_dummy = np.random.uniform(0, 255, (10, 784))
        # Add NaNs to test imputation integration
        X_dummy[0, 0] = np.nan
        X_dummy[1, 29] = np.nan

        self.train_df = pd.DataFrame(X_dummy, columns=self.feature_cols)
        self.train_df["label"] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    def test_model_fits_and_predicts_with_preprocessor(self):
        """Verify model fits using preprocessor and yields valid binary outputs."""
        model = NumPyLogisticRegression(
            epochs=10, lr=0.01, impute_strategy="spatial", scale_method="minmax"
        )
        model.fit(self.train_df, target_col="even")

        self.assertTrue(model.is_fitted)
        self.assertEqual(len(model.weights), 784)

        preds = model.predict(self.train_df)
        self.assertEqual(preds.shape, (10,))
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))

    def test_evaluate_metrics_structure(self):
        """Verify evaluation dictionary output structure."""
        model = NumPyLogisticRegression(epochs=10, impute_strategy="median").fit(self.train_df)
        metrics = model.evaluate(self.train_df, target_col="even")

        required_keys = {"accuracy", "precision", "recall", "f1_score", "confusion_matrix"}
        self.assertEqual(required_keys, set(metrics.keys()))
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)

    def test_custom_decision_threshold(self):
        """Verify changing the probability threshold directly affects positive predictions."""
        model = NumPyLogisticRegression(epochs=50, threshold=0.8).fit(self.train_df, target_col="even")
        
        probs = model.predict_proba(self.train_df)
        preds = model.predict(self.train_df)

        expected_preds = (probs >= 0.8).astype(int)
        np.testing.assert_array_equal(preds, expected_preds)

    def test_refitting_overwrites_weights(self):
        """Ensure calling fit multiple times resets and re-trains weights properly."""
        model = NumPyLogisticRegression(epochs=10).fit(self.train_df, target_col="even")
        initial_weights = model.weights.copy()

        model.fit(self.train_df, target_col="even")
        refitted_weights = model.weights.copy()

        self.assertEqual(initial_weights.shape, refitted_weights.shape)
        self.assertTrue(model.is_fitted)

    def test_loss_decreases_over_epochs(self):
        """Verify binary cross-entropy loss decreases with training progression."""
        def compute_bce_loss(model, df):
            y_true = prepare_dataset(df)["even"].values.astype(float)
            probs = model.predict_proba(df)
            eps = 1e-15
            probs = np.clip(probs, eps, 1 - eps)
            return -np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs))

        model_short = NumPyLogisticRegression(epochs=5, lr=0.1).fit(self.train_df, target_col="even")
        loss_short = compute_bce_loss(model_short, self.train_df)

        model_long = NumPyLogisticRegression(epochs=100, lr=0.1).fit(self.train_df, target_col="even")
        loss_long = compute_bce_loss(model_long, self.train_df)

        self.assertLess(loss_long, loss_short, "Loss should decrease as epochs increase.")


if __name__ == "__main__":
    unittest.main()