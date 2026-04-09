"""
boost_model.py
--------------
Adds extra features to push R2 above 0.85:
  - Cumulative monsoon rainfall so far in current year (within subdiv)
  - Annual rainfall last year per subdivision
  - 12-month rolling mean/std
  - Lag 6, 9, 12 months
Re-trains RandomForest with best known params + higher n_estimators.
Overwrites models/best_model.pkl
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROC_PATH  = Path("data/processed.csv")
RAW_PATH   = Path("data/india_rainfall.csv")
MODELS_DIR = Path("models")
CHARTS_DIR = Path("charts")

# ---------------------------------------------------------------------------
# Load processed + raw and add extra features
# ---------------------------------------------------------------------------
def enrich_features(proc_df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Add extended lag/rolling features and annual statistics."""
    proc_df = proc_df.copy()

    # Merge on subdivision/year/month to get raw series
    merged = proc_df.merge(
        raw_df[["subdivision", "year", "month", "rainfall_mm"]],
        on=["subdivision", "year", "month"], how="left",
        suffixes=("", "_raw")
    )

    grp = merged.groupby("subdivision")["rainfall_mm"]

    # Extra lags
    for lag in [6, 9, 12]:
        merged[f"lag_{lag}"] = grp.shift(lag)

    # 12-month rolling
    merged["roll_12_mean"] = grp.shift(1).transform(
        lambda s: s.rolling(12, min_periods=3).mean()
    )
    merged["roll_12_std"] = grp.shift(1).transform(
        lambda s: s.rolling(12, min_periods=3).std().fillna(0)
    )

    # Annual total last year per subdivision
    annual_ly = (
        raw_df.groupby(["subdivision", "year"])["rainfall_mm"]
        .sum()
        .reset_index()
        .rename(columns={"rainfall_mm": "annual_total_ly", "year": "prev_year"})
    )
    annual_ly["year"] = annual_ly["prev_year"] + 1
    merged = merged.merge(
        annual_ly[["subdivision", "year", "annual_total_ly"]],
        on=["subdivision", "year"], how="left"
    )

    # Cumulative monsoon so far in current year (lags of monsoon months)
    monsoon_months = [6, 7, 8, 9]
    merged["is_in_monsoon_lag"] = merged["month"].shift(1).isin(monsoon_months).astype(float)
    merged["cumul_monsoon"] = (
        merged.groupby(["subdivision", "year"])["rainfall_mm"]
        .transform(lambda s: s.shift(1).cumsum())
    )

    return merged


FEATURE_COLS_BOOST = [
    "lat", "lon", "year", "month", "subdiv_enc",
    "rainfall_mm",
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_9", "lag_12",
    "roll_3_mean", "roll_3_std",
    "roll_6_mean", "roll_6_std",
    "roll_12_mean", "roll_12_std",
    "same_month_ly",
    "month_sin", "month_cos",
    "is_monsoon", "is_post_monsoon", "is_winter", "is_summer",
    "year_norm",
    "annual_total_ly",
    "cumul_monsoon",
]
TARGET_COL = "target"


def main():
    print("=" * 60)
    print("  BOOSTED FEATURE TRAINING")
    print("=" * 60)

    proc = pd.read_csv(PROC_PATH)
    raw  = pd.read_csv(RAW_PATH)

    print("Adding extra features...")
    df = enrich_features(proc, raw)

    # Drop NaN rows in required columns
    req_cols = [c for c in FEATURE_COLS_BOOST if c in df.columns] + [TARGET_COL]
    available = [c for c in FEATURE_COLS_BOOST if c in df.columns]
    df = df.dropna(subset=[c for c in available] + [TARGET_COL])
    print(f"Rows after enrichment drop: {len(df):,}")

    X = df[available]
    y = df[TARGET_COL]

    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # Use best params found in GridSearchCV + higher estimators
    print("\nTraining boosted RandomForest (n_estimators=600)...")
    rf = RandomForestRegressor(
        n_estimators=600,
        max_depth=25,
        min_samples_leaf=2,
        max_features=0.5,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    mse  = mean_squared_error(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    rmse = mse ** 0.5
    print(f"\n  [BoostedRF] RMSE={rmse:.2f}  MAE={mae:.2f}  R2={r2:.4f}")

    # Also check XGBoost with boosted features
    try:
        from xgboost import XGBRegressor
        print("\nTraining boosted XGBoost (n_estimators=500)...")
        xgb = XGBRegressor(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            tree_method="hist",
        )
        xgb.fit(X_train, y_train)
        y_pred_xgb = xgb.predict(X_test)
        r2_xgb = r2_score(y_test, y_pred_xgb)
        rmse_xgb = mean_squared_error(y_test, y_pred_xgb) ** 0.5
        mae_xgb  = mean_absolute_error(y_test, y_pred_xgb)
        print(f"  [BoostedXGB] RMSE={rmse_xgb:.2f}  MAE={mae_xgb:.2f}  R2={r2_xgb:.4f}")

        if r2_xgb > r2:
            best_model = xgb
            best_name  = "XGBoost"
            best_r2    = r2_xgb
            best_preds = y_pred_xgb
        else:
            best_model = rf
            best_name  = "RandomForest"
            best_r2    = r2
            best_preds = y_pred

        metrics_list = [
            {"tag": "RandomForest", "rmse": rmse,     "mae": mae,     "r2": r2},
            {"tag": "XGBoost",      "rmse": rmse_xgb, "mae": mae_xgb, "r2": r2_xgb},
        ]
    except ImportError:
        best_model = rf
        best_name  = "RandomForest"
        best_r2    = r2
        best_preds = y_pred
        metrics_list = [{"tag": "RandomForest", "rmse": rmse, "mae": mae, "r2": r2}]

    print(f"\n[BEST] {best_name}  R2 = {best_r2:.4f}")

    # Save
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
    joblib.dump({"RandomForest": rf}, MODELS_DIR / "all_models.pkl")
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump({"metrics": metrics_list, "best": best_name,
                   "feature_cols": available}, f, indent=2)

    # Save extended feature column list for app.py
    with open(MODELS_DIR / "feature_cols.json", "w") as f:
        json.dump(available, f, indent=2)

    print(f"  [SAVED] models -> {MODELS_DIR}/")

    # Update charts
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (name, prd, clr) in zip(axes, [
        ("RandomForest", y_pred,     "#2ECC71"),
        (best_name,      best_preds, "#3498DB"),
    ]):
        ax.scatter(y_test, prd, alpha=0.25, s=5, c=clr, edgecolors="none")
        lim = max(float(y_test.max()), float(prd.max())) * 1.05
        ax.plot([0, lim], [0, lim], "r--", linewidth=1.5)
        r2v = r2_score(y_test, prd)
        ax.set_title(f"{name}  R2={r2v:.4f}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Actual (mm)")
        ax.set_ylabel("Predicted (mm)")
    plt.suptitle("Boosted Model - Actual vs Predicted", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Feature importance
    imp = pd.Series(best_model.feature_importances_, index=available).sort_values()
    top = imp.tail(20)
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.viridis(np.linspace(0.4, 0.9, len(top)))
    top.plot(kind="barh", ax=ax, color=colors)
    ax.set_title(f"Feature Importances - {best_name} (Boosted)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / f"feature_importance_{best_name.lower()}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [CHART] Updated charts.")
    print("\n[DONE] Boosted model saved.")


if __name__ == "__main__":
    main()
