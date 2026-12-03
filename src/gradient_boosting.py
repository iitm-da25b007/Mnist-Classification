from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.preprocessor import MNISTPreprocessor, prepare_dataset


class Node:
    """Decision Tree Node storing split criteria, child nodes, or leaf values."""

    def __init__(
        self,
        feature: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["Node"] = None,
        right: Optional["Node"] = None,
        value: Optional[float] = None,
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    @property
    def is_leaf(self) -> bool:
        return self.value is not None


class NumPyDecisionTreeRegressor:
    """
    Pure NumPy Decision Tree Regressor built for Gradient Boosting.
    Supports variance reduction splitting and leaf value updates via Newton-Raphson.
    """

    def __init__(self, max_depth: int = 3, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: Optional[Node] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumPyDecisionTreeRegressor":
        """Builds decision tree recursively on feature matrix X and residual array y."""
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:

        # implement code for a single decision tree
        n_samples, n_features = X.shape
        n_labels = len(set(y))

        if (
            depth >= self.max_depth
            or n_labels == 1
            or n_samples < self.min_samples_split
        ):
            return Node(value=float(np.mean(y)) if n_samples else 0.0)

        feat_idx, thresh = self._find_best_split(X, y, n_samples, n_features)

        if feat_idx is None:
            return Node(value=float(np.mean(y)))

        left_mask = X[:, feat_idx] <= thresh
        right_mask = ~left_mask

        if not np.any(left_mask) or not np.any(right_mask):
            return Node(value=float(np.mean(y)))

        left_X, left_y = X[left_mask], y[left_mask]
        right_X, right_y = X[right_mask], y[right_mask]

        left_child = self._build_tree(left_X, left_y, depth + 1)
        right_child = self._build_tree(right_X, right_y, depth + 1)

        return Node(
            feature=feat_idx, threshold=thresh, left=left_child, right=right_child
        )

    @staticmethod
    def _find_best_split(
        X: np.ndarray, y: np.ndarray, n_samples: int, n_features: int
    ) -> Tuple[Optional[int], Optional[float]]:

        # find the best split, based on variance reduction
        # Iterate over non-constant features
        # Candidate split thresholds (midpoints)
        # Subsample candidate thresholds for performance on high-dim data (784 pixels)
        best_variance = np.inf
        best_feature = None
        best_threshold = None

        for feat_idx in range(n_features):
            values = X[:, feat_idx]
            unique_vals = np.unique(values)
            if len(unique_vals) < 2:
                continue

            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2
            if len(thresholds) > 30:
                indices = np.linspace(0, len(thresholds) - 1, 30).astype(int)
                thresholds = thresholds[indices]

            for threshold in thresholds:
                left_mask = values <= threshold
                right_mask = values > threshold
                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)

                if n_left == 0 or n_right == 0:
                    continue
                left_residuals = y[left_mask]
                right_residuals = y[right_mask]
                left_variance = np.sum((left_residuals - np.mean(left_residuals)) ** 2)
                right_variance = np.sum(
                    (right_residuals - np.mean(right_residuals)) ** 2
                )
                variance = left_variance + right_variance

                if variance < best_variance:
                    best_variance = variance
                    best_feature = feat_idx
                    best_threshold = float(threshold)

        return best_feature, best_threshold

    def update_leaf_values_newton(
        self, X: np.ndarray, residuals: np.ndarray, probs: np.ndarray
    ) -> None:
        """
        Updates tree leaves using Friedman's 1D Newton-Raphson optimization step:
        gamma_j = sum(r_i) / sum(p_i * (1 - p_i))
        """
        self._update_node_newton(self.root, X, residuals, probs)

    def _update_node_newton(
        self,
        node: Optional[Node],
        X: np.ndarray,
        residuals: np.ndarray,
        probs: np.ndarray,
    ) -> None:

        # implement optimization step
        if node is None or len(X) == 0:
            return
        if node.is_leaf:
            num = np.sum(residuals)
            denom = np.sum(probs * (1 - probs))
            node.value = float(num / denom if denom >= 1e-12 else 0.0)
            return

        left_mask = X[:, node.feature] <= node.threshold
        right_mask = ~left_mask

        self._update_node_newton(
            node.left, X[left_mask], residuals[left_mask], probs[left_mask]
        )
        self._update_node_newton(
            node.right, X[right_mask], residuals[right_mask], probs[right_mask]
        )
        return

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts output for each sample row in X."""
        return np.array([self._predict_sample(self.root, sample) for sample in X])

    def _predict_sample(self, node: Optional[Node], sample: np.ndarray) -> float:
        if node is None:
            return 0.0
        if node.is_leaf:
            return node.value
        if sample[node.feature] <= node.threshold:
            return self._predict_sample(node.left, sample)
        return self._predict_sample(node.right, sample)


class GradientBoostingClassifier:
    """
    Gradient Boosting Classifier for binary classification based on
    Friedman's 'Greedy Function Approximation: A Gradient Boosting Machine' (2001).
    """

    def __init__(
        self,
        n_estimators: int = 30,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        threshold: float = 0.5,
        impute_strategy: str = "knn",
        scale_method: str = "minmax",
        k_neighbors: int = 5,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.threshold = threshold

        self.preprocessor = MNISTPreprocessor(
            impute_strategy=impute_strategy,
            scale_method=scale_method,
            k_neighbors=k_neighbors,
        )

        self.trees: List[NumPyDecisionTreeRegressor] = []
        self.f0: float = 0.0  # Initial log-odds base prediction
        self.is_fitted: bool = False

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Numerically stable Sigmoid function converting log-odds to probabilities."""
        # implement bounded z with -500 to 500 as limits
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(
        self, df: pd.DataFrame, target_col: str = "even"
    ) -> "GradientBoostingClassifier":
        """Fits gradient boosting ensemble using Friedman's algorithm."""
        df_input = prepare_dataset(df)
        y = df_input[target_col].values.astype(float)

        # Preprocess features
        df_processed = self.preprocessor.fit_transform(df_input)
        X = df_processed[self.preprocessor.feature_cols_].values.astype(float)

        # 1. Initialize F_0(x) with global log-odds log(p / (1 - p))
        p = np.clip(np.mean(y), 1e-10, 1 - 1e-10)
        self.f0 = float(np.log(p / (1.0 - p)))
        f = np.full(len(y), self.f0, dtype=np.float64)
        # 2. Boosting Loop
        for _ in range(self.n_estimators):
            probs = self._sigmoid(f)
            residual = y - probs
            # Fit custom NumPy decision tree to pseudo-residuals
            tree = NumPyDecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X, residual)
            # Update leaf values using 1D Newton-Raphson step for log-loss optimization
            tree.update_leaf_values_newton(X, residual, probs)
            # Update predictions F(x)
            f += self.learning_rate * tree.predict(X)

            self.trees.append(tree)

        self.is_fitted = True
        return self

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Computes raw log-odds ensemble outputs F(x)."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before making predictions.")

        df_input = df.copy()
        if "even" not in df_input.columns and "label" in df_input.columns:
            df_input = prepare_dataset(df_input)

        df_processed = self.preprocessor.transform(df_input)
        X = df_processed[self.preprocessor.feature_cols_].values.astype(float)

        f = np.full(X.shape[0], self.f0, dtype=float)
        for tree in self.trees:
            f += self.learning_rate * tree.predict(X)

        return f

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predicts positive class probabilities P(y=1|X)."""
        f = self.predict_raw(df)
        return self._sigmoid(f)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicts binary class labels (0 or 1)."""
        probs = self.predict_proba(df)
        return (probs >= self.threshold).astype(int)

    def evaluate(self, df: pd.DataFrame, target_col: str = "even") -> Dict[str, float]:
        """Computes metric evaluation dictionary."""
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
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "confusion_matrix": {
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "TN": int(tn),
            },
        }
