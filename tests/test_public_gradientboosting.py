import unittest
import numpy as np
import pandas as pd
from src.gradient_boosting import GradientBoostingClassifier


class TestPublicGradientBoosting(unittest.TestCase):

    def setUp(self):
        self.feature_cols = [f"{r+1}X{c+1}" for r in range(28) for c in range(28)]

        # Synthetic 10-sample dataset
        X_dummy = np.random.uniform(0, 255, (10, 784))
        X_dummy[0, 0] = np.nan
        X_dummy[1, 29] = np.nan

        self.train_df = pd.DataFrame(X_dummy, columns=self.feature_cols)
        self.train_df["label"] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    def test_ensemble_tree_count_and_fitting(self):
        """Verify model fits the exact requested number of decision trees."""
        n_trees = 15
        model = GradientBoostingClassifier(n_estimators=n_trees, max_depth=2)
        model.fit(self.train_df, target_col="even")

        self.assertTrue(model.is_fitted)
        self.assertEqual(len(model.trees), n_trees)

    def test_f0_initial_log_odds_computation(self):
        """Verify base model F_0 matches global training set log-odds."""
        model = GradientBoostingClassifier(n_estimators=5).fit(self.train_df, target_col="even")
        
        # 5 even labels out of 10 samples -> p = 0.5 -> log(0.5 / 0.5) = 0.0
        self.assertAlmostEqual(model.f0, 0.0, places=4)

    def test_predict_proba_range_and_shape(self):
        """Verify probability predictions output valid 1D arrays in [0, 1]."""
        model = GradientBoostingClassifier(n_estimators=10).fit(self.train_df, target_col="even")
        probs = model.predict_proba(self.train_df)

        self.assertEqual(probs.shape, (10,))
        self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all())


if __name__ == "__main__":
    unittest.main()