# main.py (or solar_pipeline.py)
#
# End-to-end pipeline for:
# - Loading NASA POWER hourly CSV (YEAR, MO, DY, HR, ALLSKY_SFC_SW_DWN)
# - Building time-based features
# - Running SVD, PCA, k-means clustering
# - Training a Linear Regression model to predict solar radiation

import io
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import StandardScaler


# =========================
# 1. Configuration
# =========================

@dataclass
class Config:
    # !!! CHANGE THIS if your CSV has a different name
    csv_path: str = "POWER_Point_Hourly_20250320_20250620_040d75N_073d98W_LST.csv"

    datetime_col: str = "datetime"
    target_col: str = "ALLSKY_SFC_SW_DWN"

    feature_cols: List[str] = None

    n_pca_components: int = 3
    n_clusters: int = 3

    def __post_init__(self):
        if self.feature_cols is None:
            # Using basic time features as predictors
            self.feature_cols = ["YEAR", "MO", "DY", "HR"]


config = Config()


# =========================
# 2. Data loading & cleaning
# =========================

def load_and_clean_data(cfg: Config) -> pd.DataFrame:
    """
    Robust loader for NASA POWER hourly CSV.

    File pattern:

    -BEGIN HEADER-
    ...
    -END HEADER-
    YEAR,MO,DY,HR,ALLSKY_SFC_SW_DWN
    2025,3,20,0,0.0
    ...

    Steps:
    - Read raw file
    - Find header line that starts with 'YEAR,'
    - Feed from that line onward to pandas
    - Build datetime from YEAR, MO, DY, HR
    """
    with open(cfg.csv_path, "r") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("YEAR,"):
            header_idx = i
            break

    if header_idx is None:
        raise RuntimeError(
            "Could not find a line starting with 'YEAR,' in the CSV. "
            "Check that csv_path points to the correct NASA POWER file."
        )

    # Join from header line onward and read with pandas
    data_str = "".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(data_str))

    # Sanity check
    expected = {"YEAR", "MO", "DY", "HR", cfg.target_col}
    missing = expected - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns in CSV after parsing: {missing}")

    # Create datetime column
    df[cfg.datetime_col] = pd.to_datetime(
        {
            "year": df["YEAR"],
            "month": df["MO"],
            "day": df["DY"],
            "hour": df["HR"],
        }
    )

    # Drop rows with missing target and sort
    df = df.dropna(subset=[cfg.target_col])
    df = df.sort_values(cfg.datetime_col).reset_index(drop=True)

    return df


def build_features_and_target(df: pd.DataFrame, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    missing = [c for c in cfg.feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns in DataFrame: {missing}")

    X = df[cfg.feature_cols].values.astype(float)
    y = df[cfg.target_col].values.astype(float)
    return X, y


# =========================
# 3. SVD helper
# =========================

def compute_svd(X_scaled: np.ndarray) -> dict:
    U, S, VT = np.linalg.svd(X_scaled, full_matrices=False)
    n_samples = X_scaled.shape[0]

    explained_variance = (S ** 2) / (n_samples - 1)
    explained_variance_ratio = explained_variance / explained_variance.sum()

    return {
        "singular_values": S,
        "explained_variance": explained_variance,
        "explained_variance_ratio": explained_variance_ratio,
    }


# =========================
# 4. PCA + k-means (unsupervised)
# =========================

@dataclass
class UnsupervisedResults:
    scaler: StandardScaler
    pca: PCA
    kmeans: KMeans
    X_scaled: np.ndarray
    X_pca: np.ndarray
    clusters: np.ndarray
    svd_info: dict


def run_unsupervised_steps(X: np.ndarray, cfg: Config) -> UnsupervisedResults:
    # 1. Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. SVD
    svd_info = compute_svd(X_scaled)

    # 3. PCA
    n_components = min(cfg.n_pca_components, X_scaled.shape[1])
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    # 4. k-means in PCA space
    kmeans = KMeans(n_clusters=cfg.n_clusters, n_init="auto", random_state=42)
    clusters = kmeans.fit_predict(X_pca)

    return UnsupervisedResults(
        scaler=scaler,
        pca=pca,
        kmeans=kmeans,
        X_scaled=X_scaled,
        X_pca=X_pca,
        clusters=clusters,
        svd_info=svd_info,
    )


# =========================
# 5. Linear Regression
# =========================

@dataclass
class RegressionResults:
    model: LinearRegression
    y_test: np.ndarray
    y_pred: np.ndarray
    metrics: dict


def train_regression_model(
    X_scaled: np.ndarray,
    y: np.ndarray,
    cluster_labels: Optional[np.ndarray] = None,
    use_temporal_split: bool = True,
) -> RegressionResults:
    if cluster_labels is not None:
        X_scaled = np.hstack([X_scaled, cluster_labels.reshape(-1, 1)])

    if use_temporal_split:
        tscv = TimeSeriesSplit(n_splits=5)
        last_train_idx, last_test_idx = None, None
        for tr_idx, te_idx in tscv.split(X_scaled):
            last_train_idx, last_test_idx = tr_idx, te_idx

        X_train, X_test = X_scaled[last_train_idx], X_scaled[last_test_idx]
        y_train, y_test = y[last_train_idx], y[last_test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)  # <--- manual RMSE, no 'squared' kwarg

    metrics = {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mean_absolute_error(y_test, y_pred),
        "R2": r2_score(y_test, y_pred),
    }

    return RegressionResults(model, y_test, y_pred, metrics)


# =========================
# 6. Pipeline Runner
# =========================

def run_pipeline(cfg: Config = config):
    # 1. Load & clean
    df = load_and_clean_data(cfg)

    # 2. Features & target
    X, y = build_features_and_target(df, cfg)

    # 3. SVD + PCA + k-means
    unsup = run_unsupervised_steps(X, cfg)

    # 4. Linear Regression
    reg = train_regression_model(
        unsup.X_scaled,
        y,
        cluster_labels=unsup.clusters,
        use_temporal_split=True,
    )

    # 5. Print for debugging/report
    print("\n=== Dataset Info ===")
    print(f"Rows: {df.shape[0]}, Features: {len(cfg.feature_cols)}")
    print(f"Feature columns: {cfg.feature_cols}")
    print(f"Target column: {cfg.target_col}")

    print("\n=== SVD Explained Variance Ratio ===")
    print(unsup.svd_info["explained_variance_ratio"])

    print("\n=== PCA Explained Variance Ratio ===")
    print(unsup.pca.explained_variance_ratio_)

    print("\n=== Regression Metrics (Test Set) ===")
    for k, v in reg.metrics.items():
        print(f"{k}: {v:.4f}")


# =========================
# 7. Main
# =========================

if __name__ == "__main__":
    run_pipeline()
