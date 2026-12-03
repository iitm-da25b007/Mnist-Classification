import json
import os
import unittest

import pandas as pd

from src.gradient_boosting import GradientBoostingClassifier
from src.hierarchical_svm import HierarchicalMultiClassSVM
from src.logistic_regression import NumPyLogisticRegression


class TestMNISTModelPerformance(unittest.TestCase):
    """Train the classifiers on a reproducible MNIST subset and save held-out metrics."""

    @classmethod
    def setUpClass(cls):
        cls.project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        train_path = os.path.join(cls.project_root, "data", "mnist_train.csv")
        test_path = os.path.join(cls.project_root, "data", "mnist_test1.csv")

        if not os.path.isfile(train_path) or not os.path.isfile(test_path):
            raise FileNotFoundError(
                "Performance evaluation requires data/mnist_train.csv and "
                "data/mnist_test1.csv."
            )

        train_source = pd.read_csv(train_path)
        test_source = pd.read_csv(test_path)

        # Keep every class represented and the run small enough for a local test suite.
        cls.train_df = (
            train_source.groupby("label", group_keys=False)
            .sample(n=200, random_state=42)
            .reset_index(drop=True)
        )
        cls.test_df = (
            test_source.groupby("label", group_keys=False)
            .sample(n=100, random_state=42)
            .reset_index(drop=True)
        )

    @staticmethod
    def _binary_metrics(model, frame):
        metrics = model.evaluate(frame, target_col="even")
        return {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "confusion_matrix": metrics["confusion_matrix"],
        }

    def test_models_meet_baseline_and_write_metrics(self):
        results = {
            "dataset": "MNIST CSV",
            "sampling": {
                "strategy": "stratified by digit label",
                "training_samples": int(len(self.train_df)),
                "test_samples": int(len(self.test_df)),
                "random_state": 42,
            },
            "models": {},
        }

        logistic = NumPyLogisticRegression(
            lr=0.2,
            epochs=200,
            impute_strategy="median",
            scale_method="minmax",
        )
        logistic.fit(self.train_df, target_col="even")
        logistic_metrics = self._binary_metrics(logistic, self.test_df)
        results["models"]["logistic_regression_even_digit"] = {
            "config": {"learning_rate": 0.2, "epochs": 200},
            "metrics": logistic_metrics,
        }
        self.assertGreaterEqual(
            logistic_metrics["accuracy"], 0.80,
            "Logistic regression should reach at least 80% even/odd accuracy.",
        )

        boosting = GradientBoostingClassifier(
            n_estimators=15,
            learning_rate=0.1,
            max_depth=2,
            impute_strategy="median",
            scale_method="minmax",
        )
        boosting.fit(self.train_df, target_col="even")
        boosting_metrics = self._binary_metrics(boosting, self.test_df)
        results["models"]["gradient_boosting_even_digit"] = {
            "config": {"n_estimators": 15, "learning_rate": 0.1, "max_depth": 2},
            "metrics": boosting_metrics,
        }
        self.assertGreaterEqual(
            boosting_metrics["accuracy"], 0.80,
            "Gradient boosting should reach at least 80% even/odd accuracy.",
        )

        svm = HierarchicalMultiClassSVM(
            lr=0.001,
            lambda_param=0.001,
            epochs=30,
            impute_strategy="median",
            scale_method="minmax",
        )
        svm.fit(self.train_df, target_col="label")
        svm_metrics = svm.evaluate(self.test_df, target_col="label")
        results["models"]["hierarchical_svm_digit"] = {
            "config": {"learning_rate": 0.001, "lambda_param": 0.001, "epochs": 30},
            "metrics": svm_metrics,
        }
        self.assertGreaterEqual(
            svm_metrics["accuracy"], 0.60,
            "Hierarchical SVM should reach at least 60% ten-class accuracy.",
        )

        results_dir = os.path.join(self.project_root, "results")
        os.makedirs(results_dir, exist_ok=True)
        output_path = os.path.join(results_dir, "classification_performance.json")
        with open(output_path, "w", encoding="utf-8") as output_file:
            json.dump(results, output_file, indent=2)
            output_file.write("\n")

        self.assertTrue(os.path.isfile(output_path))


if __name__ == "__main__":
    unittest.main()
