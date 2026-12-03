from typing import List, Optional, Union
import numpy as np
import pandas as pd


class MNISTScaler:
    """
    Feature Scaler for MNIST pixel data.
    Supports Min-Max, Standardization (Z-score), Max-Abs, and None.
    """

    def __init__(self, method: str = "minmax"):
        self.method = method.lower()
        self.min_ = None
        self.scale_ = None
        self.mean_ = None
        self.std_ = None

    def fit(self, X: pd.DataFrame, feature_cols: List[str]):
        """Learns scaling parameters from training data."""
        X_vals = X[feature_cols].values.astype(float)

        if self.method in ["minmax", "pixel_norm"]:
            # for these methods, scale is difference between max and min values
            # set scale to 1 if it is zero
            # Avoid divide-by-zero for constant columns
            self.min_ = np.nanmin(X_vals, axis=0)
            max_vals = np.nanmax(X_vals, axis=0)
            self.scale_ = max_vals - self.min_
            self.scale_[~np.isfinite(self.scale_) | (self.scale_ == 0)] = 1.0

        elif self.method == "standard":
            # for these methods, find mean and std
            # Avoid divide-by-zero for zero variance columns
            self.mean_ = np.nanmean(X_vals, axis=0)
            self.std_ = np.nanstd(X_vals, axis=0)
            self.std_[~np.isfinite(self.std_) | (self.std_ == 0)] = 1.0

        elif self.method == "max_abs":
            # pick max of absolute values of X
            # set scale to 1 if 0
            self.scale_ = np.nanmax(np.abs(X_vals), axis=0)
            self.scale_[~np.isfinite(self.scale_) | (self.scale_ == 0)] = 1.0

        return self

    def transform(self, X: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """Transforms features using learned scaling statistics."""
        X_vals = X.copy()
        X_out = X_vals[feature_cols].values.astype(float)
        # implement scaling methods here
        if self.method in ["minmax", "pixel_norm"]:
            X_out = (X_out - self.min_) / self.scale_

        elif self.method == "standard":
            X_out = (X_out - self.mean_) / self.std_

        elif self.method == "max_abs":
            X_out = X_out / self.scale_

        X_vals[feature_cols] = X_out

        return X_vals


class MNISTImputer:
    """
    Label-Agnostic Imputer for MNIST pixel data.
    Supported Strategies: 'spatial', 'knn', 'median', 'mean'.
    """

    def __init__(
        self,
        strategy: str = "spatial",
        grid_shape=(28, 28),
        k_neighbors: int = 5,
    ):
        self.strategy = strategy.lower()
        self.grid_shape = grid_shape
        self.k_neighbors = k_neighbors
        self.global_column_stats_ = None
        self.feature_cols_: Optional[List[str]] = None
        self.train_features_: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, feature_cols: List[str]):
        """Learns feature imputation statistics from training data."""
        self.feature_cols_ = feature_cols
        X_features = X[self.feature_cols_]

        if self.strategy in ["spatial", "median", "knn"]:
            # get median values for global_column_stats
            self.global_column_stats_ = X_features.median(axis=0).fillna(0.0)
        elif self.strategy == "mean":
            # get mean values for global_column_stats
            self.global_column_stats_ = X_features.mean(axis=0).fillna(0.0)

        self.global_column_stats_ = np.nan_to_num(self.global_column_stats_, nan=0.0)
        if self.strategy == "knn":
            F = X_features.values.astype(float)
            order = np.argsort(np.isnan(F).sum(axis=1))[:5000]
            self.train_features_ = F[order]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Imputes missing pixel features."""
        X_out = X.copy()
        features = X_out[self.feature_cols_].values.astype(float)

        if self.strategy == "spatial":
            features = self._spatial_transform(features)
        elif self.strategy == "knn":
            features = self._knn_transform(features)
        elif self.strategy in ["median", "mean"]:
            X_out[self.feature_cols_] = X_out[self.feature_cols_].fillna(
                pd.Series(self.global_column_stats_, index=self.feature_cols_)
            )
            return X_out

        # Catch-all safety fill using global statistics
        X_filled = pd.DataFrame(features, columns=self.feature_cols_, index=X_out.index)

        X_out[self.feature_cols_] = X_filled.fillna(
            pd.Series(self.global_column_stats_, index=self.feature_cols_)
        )

        return X_out

    def _spatial_transform(self, features: np.ndarray) -> np.ndarray:

        # implement an imputation strategy
        # based on information in the current image
        rows, cols = self.grid_shape
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, 1), (1, -1)]

        for i in range(len(features)):
            image = features[i].reshape(rows, cols)
            if not np.isnan(image).any():
                continue

            for _ in range(3):
                missing = np.isnan(image)
                if not missing.any():
                    break
                cpy = image.copy()
                filled_any = False

                for r, c in zip(*np.where(missing)):
                    vals = []
                    for dr, dc in offsets:
                        nr, nc = r + dr, c + dc
                        if (
                            0 <= nr < rows
                            and 0 <= nc < cols
                            and not np.isnan(cpy[nr, nc])
                        ):
                            vals.append(cpy[nr, nc])
                    if vals:
                        image[r, c] = np.mean(vals)
                        filled_any = True

                if not filled_any:
                    break

            features[i] = image.ravel()

        return features

    def _knn_transform(self, features: np.ndarray, batch_size: int = 512) -> np.ndarray:

        # implement an imputation strategy
        # based on information in similar images
        result = features.copy()
        train = self.train_features_

        k = max(1, int(self.k_neighbors))
        k = min(k, train.shape[0])

        mask_train = np.isfinite(train).astype(np.float32)
        # missing training pixels replaced by zero
        replaced_train = np.where(mask_train > 0, train, 0.0).astype(np.float32)
        T2 = replaced_train**2

        incomplete = np.where(np.isnan(result).any(axis=1))[0]
        for start in range(0, len(incomplete), batch_size):
            idx = incomplete[start : start + batch_size]
            incomplete_images = result[idx]
            mask_incomplete = np.isfinite(incomplete_images).astype(np.float32)
            replaced_incomplete = np.where(
                mask_incomplete > 0, incomplete_images, 0.0
            ).astype(np.float32)

            sq_sum = (
                (replaced_incomplete**2) @ mask_train.T
                - 2.0 * (replaced_incomplete @ replaced_train.T)
                + mask_incomplete @ T2.T
            )
            count = mask_incomplete @ mask_train.T
            with np.errstate(divide="ignore", invalid="ignore"):
                distances = np.where(count > 0, sq_sum / count, np.inf)

            neighbors = np.argpartition(distances, k - 1, axis=1)[:, :k]
            neighbor_vals = train[neighbors]
            with np.errstate(all="ignore"):
                fill = np.nanmean(neighbor_vals, axis=1)

            miss = np.isnan(incomplete_images)
            incomplete_images[miss] = fill[miss]
            result[idx] = incomplete_images

        return result


class MNISTPreprocessor:
    """
    Unified Preprocessor combining Imputation and Scaling into a single pipeline.
    """

    def __init__(
        self,
        impute_strategy: str = "spatial",
        scale_method: str = "minmax",
        grid_shape=(28, 28),
        k_neighbors: int = 5,
    ):
        self.imputer = MNISTImputer(
            strategy=impute_strategy, grid_shape=grid_shape, k_neighbors=k_neighbors
        )
        self.scaler = MNISTScaler(method=scale_method)
        self.feature_cols_: Optional[List[str]] = None

    def _detect_feature_columns(self, df: pd.DataFrame) -> List[str]:
        targets = {"label", "even", "target", "y"}
        return [c for c in df.columns if c not in targets]

    def fit(self, X: pd.DataFrame):
        """Learns both imputation and scaling parameters."""
        self.feature_cols_ = self._detect_feature_columns(X)

        # Fit imputer first
        self.imputer.fit(X, self.feature_cols_)
        X_imputed = self.imputer.transform(X)

        # Fit scaler on imputed features
        self.scaler.fit(X_imputed, self.feature_cols_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Applies imputation and feature scaling."""
        if self.feature_cols_ is None:
            raise RuntimeError("Preprocessor must be fitted before transform.")

        X_imputed = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imputed, self.feature_cols_)
        return X_scaled

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def prepare_dataset(
    df: pd.DataFrame,
    preprocessor: Optional[MNISTPreprocessor] = None,
    fit: bool = False,
) -> pd.DataFrame:
    """Helper function to derive targets and execute full preprocessing."""
    df_clean = df.copy()

    if "label" in df_clean.columns and "even" not in df_clean.columns:
        df_clean["even"] = (df_clean["label"] % 2 == 0).astype(int)

    if preprocessor is not None:
        if fit:
            df_clean = preprocessor.fit_transform(df_clean)
        else:
            df_clean = preprocessor.transform(df_clean)

    return df_clean
