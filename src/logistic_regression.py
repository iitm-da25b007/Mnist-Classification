from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.preprocessor import MNISTPreprocessor, prepare_dataset


class NumPyLogisticRegression:
    """
    Binary Logistic Regression classifier built purely with NumPy.
    Delegates feature imputation and scaling to MNISTPreprocessor.
    """

    def __init__(
        self,
        lr: float = 0.1,
        epochs: int = 1000,
        threshold: float = 0.5,
        impute_strategy: str = "spatial",
        scale_method: str = "minmax",
        k_neighbors: int = 5,
    ):
        self.lr = lr
        self.epochs = epochs
        self.threshold = threshold
        self.preprocessor = MNISTPreprocessor(
            impute_strategy=impute_strategy,
            scale_method=scale_method,
            k_neighbors=k_neighbors,
        )
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.is_fitted: bool = False

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Numerically stable Sigmoid activation function."""
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, df: pd.DataFrame, target_col: str = "even") -> "NumPyLogisticRegression":
        """Fits preprocessor and optimizes weights using gradient descent."""
        # Ensure target column exists
        df_input = prepare_dataset(df)
        y = df_input[target_col].values.astype(float)

        # Fit preprocessor on full dataframe and extract standardized feature matrix
        df_processed = self.preprocessor.fit_transform(df_input)
        X = df_processed[self.preprocessor.feature_cols_].values.astype(float)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        # Gradient Descent Optimization
        for _ in range(self.epochs):
            linear_model = np.dot(X, self.weights) + self.bias
            predictions = self._sigmoid(linear_model)

            # Compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (predictions - y))
            db = (1 / n_samples) * np.sum(predictions - y)

            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        self.is_fitted = True
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before making predictions.")

        df_input = df.copy()
        if "even" not in df_input.columns and "label" in df_input.columns:
            df_input = prepare_dataset(df_input)

        # Transform features using fitted preprocessor
        df_processed = self.preprocessor.transform(df_input)
        X = df_processed[self.preprocessor.feature_cols_].values.astype(float)

        linear_model = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_model)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        probabilities = self.predict_proba(df)
        return (probabilities >= self.threshold).astype(int)

    def evaluate(self, df: pd.DataFrame, target_col: str = "even") -> Dict[str, float]:
        df_input = prepare_dataset(df)
        y_true = df_input[target_col].values.astype(int)
        y_pred = self.predict(df_input)

        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tn = np.sum((y_true == 0) & (y_pred == 0))

        accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "confusion_matrix": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)},
        }