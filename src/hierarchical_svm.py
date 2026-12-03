from typing import Dict, List, Optional, Tuple, Set
import numpy as np
import pandas as pd

from src.preprocessor import MNISTPreprocessor, prepare_dataset


class BinarySVM:
    """Plain NumPy SGD implementation of Linear Support Vector Machine (L2 Regularized)."""

    def __init__(
        self, lr: float = 0.001, lambda_param: float = 0.001, epochs: int = 200
    ):
        self.lr = lr
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinarySVM":
        """Fits binary linear SVM using SGD with hinge loss gradient. Expects y in {-1, +1}."""
        # implement a binary decision tree
        np.random.seed(42)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        n_samples, n_features = X.shape

        self.weights = np.zeros((n_features, 1))
        self.bias = 0.0

        for epoch in range(self.epochs):
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            lr_t = self.lr / (1.0 + 0.05 * epoch)

            for idx in indices:
                x_i = X[idx]
                y_i = y[idx][0]

                condition = (y_i * (np.dot(x_i, self.weights) + self.bias)) >= 1

                if condition:
                    dw = self.lambda_param * self.weights
                    db = 0.0
                else:
                    dw = self.lambda_param * self.weights - y_i * x_i.reshape(-1, 1)
                    db = -y_i

                self.weights -= lr_t * dw
                self.bias -= lr_t * db

        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return np.dot(X, self.weights) + self.bias

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.predict_score(X) >= 0, 1, -1)


class TreeNode:
    """Internal node in the Hierarchical SVM binary decision tree."""

    def __init__(self, classes: Set[int]):
        self.classes = classes
        self.left_classes: Set[int] = set()
        self.right_classes: Set[int] = set()
        self.left_child: Optional["TreeNode"] = None
        self.right_child: Optional["TreeNode"] = None
        self.svm: Optional[BinarySVM] = None

    @property
    def is_leaf(self) -> bool:
        return len(self.classes) == 1


class HierarchicalMultiClassSVM:
    """
    Hierarchical Multi-Class SVM classifier built using plain NumPy.
    Decomposes multi-class decision boundaries into a logarithmic binary tree.
    """

    def __init__(
        self,
        lr: float = 0.001,
        lambda_param: float = 0.001,
        epochs: int = 150,
        impute_strategy: str = "spatial",
        scale_method: str = "minmax",
        k_neighbors: int = 5,
    ):
        self.lr = lr
        self.lambda_param = lambda_param
        self.epochs = epochs

        self.preprocessor = MNISTPreprocessor(
            impute_strategy=impute_strategy,
            scale_method=scale_method,
            k_neighbors=k_neighbors,
        )

        self.root: Optional[TreeNode] = None
        self.is_fitted: bool = False

    def _build_and_train_tree(
        self, node: TreeNode, X: np.ndarray, y: np.ndarray
    ) -> None:
        if node.is_leaf:
            return

        # sort classes and choose mid point
        classes = list(node.classes)
        classes.sort()
        n_classes = len(classes)
        mid = n_classes // 2
        # assign  left and right classes
        node.left_classes = set(classes[:mid])
        node.right_classes = set(classes[mid:])
        # Mask samples belonging to current node's classes
        mask = np.isin(y, list(classes))

        # filter for observations that are relevant at this node
        X_node = X[mask]
        y_node = y[mask]
        # Convert labels to binary targets (-1 for Left branch, +1 for Right branch)
        y_binary = np.where(np.isin(y_node, list(node.left_classes)), -1, 1)
        # fit a SVM model to seperate out two groups
        node.svm = BinarySVM(
            lr=self.lr, lambda_param=self.lambda_param, epochs=self.epochs
        )
        node.svm.fit(X_node, y_binary)
        # assign classes to left and right child
        node.left_child = TreeNode(classes=node.left_classes)
        node.right_child = TreeNode(classes=node.right_classes)
        # build SVMs for left and right child
        self._build_and_train_tree(node.left_child, X, y)
        self._build_and_train_tree(node.right_child, X, y)

    def fit(
        self, df: pd.DataFrame, target_col: str = "label"
    ) -> "HierarchicalMultiClassSVM":
        df_input = df.copy()
        y = df_input[target_col].values.astype(int)

        # preprocess data and assign features to X
        df_processed = prepare_dataset(
            df_input, preprocessor=self.preprocessor, fit=True
        )
        X = df_processed[self.preprocessor.feature_cols_].values.astype(float)
        # assign all unique classes to root node
        unique_classes = set(y)
        self.root = TreeNode(classes=unique_classes)
        # build tree
        self._build_and_train_tree(self.root, X, y)
        self.is_fitted = True
        return self

    def _predict_sample(self, node: TreeNode, sample: np.ndarray) -> int:

        # predict class for a sample
        if node.is_leaf:
            return next(iter(node.classes))

        pred = node.svm.predict(sample.reshape(1, -1))[0]

        if pred == -1:
            return self._predict_sample(node.left_child, sample)
        else:
            return self._predict_sample(node.right_child, sample)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before making predictions.")

        df_input = df.copy()
        df_processed = self.preprocessor.transform(df_input)
        X = df_processed[self.preprocessor.feature_cols_].values.astype(float)

        predictions = [self._predict_sample(self.root, x) for x in X]
        return np.array(predictions)

    def evaluate(self, df: pd.DataFrame, target_col: str = "label") -> Dict[str, float]:
        df_input = df.copy()
        y_true = df_input[target_col].values.astype(int)
        y_pred = self.predict(df_input)

        accuracy = np.mean(y_true == y_pred)

        # Compute Macro-Averaged Precision, Recall, and F1 Score
        classes = np.unique(y_true)
        precisions, recalls, f1s = [], [], []

        # implement tp, fp, fn, tn for all classes
        for c in classes:
            tp = np.sum((y_true == c) & (y_pred == c))
            fp = np.sum((y_true != c) & (y_pred == c))
            fn = np.sum((y_true == c) & (y_pred != c))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                (2 * precision * recall) / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

        return {
            "accuracy": float(accuracy),
            "macro_precision": float(np.mean(precisions)),
            "macro_recall": float(np.mean(recalls)),
            "macro_f1_score": float(np.mean(f1s)),
        }
