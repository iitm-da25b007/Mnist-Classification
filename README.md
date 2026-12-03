# MNIST Classification

A NumPy-based implementation of classification algorithms for MNIST digit data, with a shared preprocessing pipeline for missing-value imputation and feature scaling.

## Models

- **Logistic regression** — binary even/odd digit classification trained with gradient descent.
- **Gradient boosting** — binary classification using custom decision trees and Newton updates for leaf values.
- **Hierarchical SVM** — multiclass classification using a tree of binary linear SVMs.

## Preprocessing

`MNISTPreprocessor` combines pixel imputation and scaling. Available imputation methods include spatial neighbors, k-nearest neighbors, median, and mean. Scaling options include min-max, standard, and max-absolute scaling.

`prepare_dataset` derives an even/odd target from the digit label when needed. The classifiers accept pandas DataFrames containing pixel features and the appropriate target column.

## Tests

Run the test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The performance test evaluates the models on a reproducible stratified sample and writes metrics to `results/classification_performance.json`.
