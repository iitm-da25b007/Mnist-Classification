import unittest
import numpy as np
import pandas as pd
from src.preprocessor import MNISTScaler, MNISTImputer, MNISTPreprocessor, prepare_dataset


class TestPublicPreprocessor(unittest.TestCase):

    def setUp(self):
        self.feature_cols = [f"{r+1}X{c+1}" for r in range(28) for c in range(28)]

        # Synthetic test dataset (3 samples x 784 features)
        data = np.full((3, 784), 100.0)
        # Introduce NaNs into sample 0 and sample 1
        data[0, 0] = np.nan   # Pixel 1X1 missing
        data[1, 29] = np.nan  # Pixel 2X2 missing

        self.sample_df = pd.DataFrame(data, columns=self.feature_cols)
        self.sample_df["label"] = [3, 4, 7]

    def test_imputer_removes_all_nans(self):
        """Verify all imputer strategies remove NaNs entirely."""
        for strategy in ["spatial", "median", "mean"]:
            imputer = MNISTImputer(strategy=strategy)
            imputed_df = imputer.fit(self.sample_df, self.feature_cols).transform(self.sample_df)
            
            nan_count = imputed_df[self.feature_cols].isna().sum().sum()
            self.assertEqual(
                nan_count, 0, f"Strategy '{strategy}' left NaNs in feature columns."
            )

    def test_scaler_output_ranges(self):
        """Verify minmax scaling bounds output values to [0, 1]."""
        # Create dummy complete data
        complete_df = self.sample_df.fillna(0.0)
        scaler = MNISTScaler(method="minmax")
        scaled_df = scaler.fit(complete_df, self.feature_cols).transform(complete_df, self.feature_cols)

        vals = scaled_df[self.feature_cols].values
        self.assertGreaterEqual(vals.min(), 0.0)
        self.assertLessEqual(vals.max(), 1.0)

    def test_unified_preprocessor_pipeline(self):
        """Verify MNISTPreprocessor handles combined imputation and scaling."""
        preprocessor = MNISTPreprocessor(impute_strategy="median", scale_method="minmax")
        clean_df = preprocessor.fit_transform(self.sample_df)

        self.assertEqual(clean_df[preprocessor.feature_cols_].isna().sum().sum(), 0)
        self.assertIn("even", prepare_dataset(clean_df).columns)


if __name__ == "__main__":
    unittest.main()