# MNIST Classification Models

A NumPy-based classification project with three models and a shared preprocessing pipeline for 28×28 pixel data.

## Models

- **Logistic regression** (`NumPyLogisticRegression`): binary classifier trained with gradient descent. By default, it predicts whether an MNIST digit is even.
- **Gradient boosting** (`GradientBoostingClassifier`): binary classifier using custom NumPy decision trees fitted to pseudo-residuals, with Newton updates for leaf values.
- **Hierarchical SVM** (`HierarchicalMultiClassSVM`): multiclass classifier that arranges binary linear SVMs in a tree of class splits.

## Preprocessing

`MNISTPreprocessor` combines missing-pixel imputation and feature scaling. Imputation options include spatial neighbors, nearest neighbors, median, and mean. Scaling options include min-max, standard, max-absolute, or no scaling. The fitted preprocessing statistics are reused when transforming new data.

`prepare_dataset` derives an `even` binary target from a `label` column when needed. The models accept pandas DataFrames with pixel columns and the relevant target column.

## Tests

Run the tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests build small synthetic MNIST-shaped data frames, so they do not require the CSV files in `data/`.

## Data

The `data/` folder contains local MNIST-format CSV files. Their source and redistribution terms are not recorded here. Verify those terms before adding the CSVs to a public repository; the code and tests do not depend on them.
