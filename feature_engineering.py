"""
feature_engineering.py
-----------------------
Loads raw rainfall CSV, handles missing values, and engineers:
  - Lag features (1, 2, 3 months)
  - Rolling statistics (3-month, 6-month window mean/std)
  - Seasonal dummies (monsoon, post-monsoon, rabi, summer)
  - Cyclical encodings for month (sin/cos)
  - Subdivision label encoding + lat/lon pass-through
  - Target: next-month rainfall (shift -1 within each subdivision)

Saves processed data to data/processed.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")


# ── Constants ────────────────────────────────────────────────────────────────
RAW_PATH  = Path("data/india_rainfall.csv")
PROC_PATH = Path("data/processed.csv")
ENC_PATH  = Path("data/label_encoder.pkl")


def load_and_clean(path: Path) -> pd.DataFrame:
    """Load CSv and handle missing values."""
    df = pd.read_csv(path)
    df = df.sort_values(["subdivision", "year", "month"]).reset_index(drop=True)

    # Forward-fill then backward-fill within each subdivision
    df["rainfall_mm"] = (
        df.groupby("subdivision")["rainfall_mm"]
          .transform(lambda s: s.ffill().bfill())
    )
    # Any remaining NaNs (all-NaN subdivisions – shouldn't happen): median impute
    df["rainfall_mm"] = df["rainfall_mm"].fillna(df["rainfall_mm"].median())
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Within each subdivision, add lag 1-3 months + rolling stats."""
    grp = df.groupby("subdivision")["rainfall_mm"]

    for lag in [1, 2, 3]:
        df[f"lag_{lag}"] = grp.shift(lag)

    # Rolling windows (computed on shifted data to avoid leakage)
    df["roll_3_mean"] = grp.shift(1).transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["roll_3_std"]  = grp.shift(1).transform(lambda s: s.rolling(3, min_periods=1).std().fillna(0))
    df["roll_6_mean"] = grp.shift(1).transform(lambda s: s.rolling(6, min_periods=1).mean())
    df["roll_6_std"]  = grp.shift(1).transform(lambda s: s.rolling(6, min_periods=1).std().fillna(0))

    # Same-month last year
    df["same_month_ly"] = grp.shift(12)
    return df


def add_seasonal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical month encoding and season dummies."""
    # Cyclical
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Season dummies
    df["is_monsoon"]      = df["month"].isin([6, 7, 8, 9]).astype(int)   # Jun-Sep
    df["is_post_monsoon"] = df["month"].isin([10, 11]).astype(int)        # Oct-Nov
    df["is_winter"]       = df["month"].isin([12, 1, 2]).astype(int)      # Dec-Feb
    df["is_summer"]       = df["month"].isin([3, 4, 5]).astype(int)       # Mar-May

    # Long-term trend feature
    df["year_norm"] = (df["year"] - df["year"].min()) / (df["year"].max() - df["year"].min())
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Target = next month's rainfall within same subdivision."""
    df["target"] = df.groupby("subdivision")["rainfall_mm"].shift(-1)
    return df


def encode_subdivisions(df: pd.DataFrame):
    """Label-encode subdivision names."""
    import joblib
    le = LabelEncoder()
    df["subdiv_enc"] = le.fit_transform(df["subdivision"])
    joblib.dump(le, ENC_PATH)
    return df, le


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_lag_features(df)
    df = add_seasonal_features(df)
    df = add_target(df)
    df, _ = encode_subdivisions(df)
    return df


def main():
    print("Loading and cleaning raw data...")
    df = load_and_clean(RAW_PATH)
    print(f"  Raw rows: {len(df):,}  | Missing: {df['rainfall_mm'].isna().sum()}")

    print("Engineering features...")
    df = build_features(df)

    # Drop rows with NaN in features or target (first 3 rows per subdivision + last 1)
    before = len(df)
    df = df.dropna(subset=[f"lag_{i}" for i in [1,2,3]] + ["target", "same_month_ly"])
    after = len(df)
    print(f"  Dropped {before - after:,} rows with NaN (lags/target). Remaining: {after:,}")

    PROC_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(PROC_PATH, index=False)
    print(f"[OK] Processed data saved -> {PROC_PATH}")
    print(f"\nFeature columns: {[c for c in df.columns if c not in ['subdivision','region']]}")
    return df


if __name__ == "__main__":
    main()
