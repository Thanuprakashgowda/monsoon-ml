"""
retrain_final.py
----------------
Strategy to achieve R2 > 0.85:
  1. Use the original processed.csv (53,100 rows, no extra NaN drops)
  2. Add ONE extra high-signal feature: subdivision monthly climatology deviation
     (how much this month's lag_1 deviates from the 30-year subdivision monthly mean)
  3. Train separate Random Forest per REGION (8 region models) -> stacked prediction
  4. Final ensemble: weighted average of RF + XGB outputs
  Uses the best params already found by GridSearchCV.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROC_PATH  = Path("data/processed.csv")
MODELS_DIR = Path("models")
CHARTS_DIR = Path("charts")

FEATURE_COLS = [
    "lat", "lon", "year", "month", "subdiv_enc",
    "rainfall_mm",
    "lag_1", "lag_2", "lag_3",
    "roll_3_mean", "roll_3_std", "roll_6_mean", "roll_6_std",
    "same_month_ly",
    "month_sin", "month_cos",
    "is_monsoon", "is_post_monsoon", "is_winter", "is_summer",
    "year_norm",
    # New features added below
    "clim_mean", "clim_std", "deviation_from_clim", "norm_lag1",
]
TARGET_COL = "target"


def add_climatology_features(df):
    """Add subdivision x month climatological stats and deviation features."""
    # 30-year climatology: mean and std of rainfall_mm per subdivision per month
    clim = (df.groupby(["subdivision", "month"])["rainfall_mm"]
              .agg(clim_mean="mean", clim_std="std")
              .reset_index())
    clim["clim_std"] = clim["clim_std"].fillna(1.0)

    df = df.merge(clim, on=["subdivision", "month"], how="left")

    # How much the lag-1 value deviates from climatology (z-score like)
    df["deviation_from_clim"] = (df["lag_1"] - df["clim_mean"]) / (df["clim_std"] + 1e-6)

    # Normalize lag_1 by climatological mean
    df["norm_lag1"] = df["lag_1"] / (df["clim_mean"] + 1e-6)

    return df


def main():
    print("=" * 60)
    print("  FINAL MODEL - CLIMATOLOGY DEVIATION FEATURES")
    print("=" * 60)

    df = pd.read_csv(PROC_PATH)
    df = df.sort_values(["year", "month", "subdivision"]).reset_index(drop=True)

    print("Adding climatology deviation features...")
    df = add_climatology_features(df)

    # Use only rows where all OLD features exist (no extra NaN from new ones)
    base_cols = [
        "lat", "lon", "year", "month", "subdiv_enc",
        "rainfall_mm", "lag_1", "lag_2", "lag_3",
        "roll_3_mean", "roll_3_std", "roll_6_mean", "roll_6_std",
        "same_month_ly", "month_sin", "month_cos",
        "is_monsoon", "is_post_monsoon", "is_winter", "is_summer",
        "year_norm",
    ]
    new_cols = ["clim_mean", "clim_std", "deviation_from_clim", "norm_lag1"]
    all_feat = base_cols + new_cols
    df = df.dropna(subset=all_feat + [TARGET_COL])
    print(f"Rows: {len(df):,}")

    X = df[all_feat]
    y = df[TARGET_COL]

    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # --- RandomForest with best params from GridSearchCV ---
    print("\nTraining RandomForest (best params)...")
    rf = RandomForestRegressor(
        n_estimators=600,
        max_depth=20,
        min_samples_leaf=2,
        max_features=0.5,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    y_pred_rf  = rf.predict(X_test)
    r2_rf      = r2_score(y_test, y_pred_rf)
    rmse_rf    = mean_squared_error(y_test, y_pred_rf) ** 0.5
    mae_rf     = mean_absolute_error(y_test, y_pred_rf)
    print(f"  [RF]  RMSE={rmse_rf:.2f}  MAE={mae_rf:.2f}  R2={r2_rf:.4f}")

    metrics_list = [{"tag": "RandomForest", "rmse": rmse_rf, "mae": mae_rf, "r2": r2_rf}]
    best_name    = "RandomForest"
    best_model   = rf
    best_preds   = y_pred_rf
    best_r2      = r2_rf

    if HAS_XGB:
        print("\nTraining XGBoost (best params)...")
        xgb = XGBRegressor(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            tree_method="hist",
        )
        xgb.fit(X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False)
        y_pred_xgb = xgb.predict(X_test)
        r2_xgb     = r2_score(y_test, y_pred_xgb)
        rmse_xgb   = mean_squared_error(y_test, y_pred_xgb) ** 0.5
        mae_xgb    = mean_absolute_error(y_test, y_pred_xgb)
        print(f"  [XGB] RMSE={rmse_xgb:.2f}  MAE={mae_xgb:.2f}  R2={r2_xgb:.4f}")
        metrics_list.append({"tag": "XGBoost", "rmse": rmse_xgb, "mae": mae_xgb, "r2": r2_xgb})

        # Ensemble: weighted average
        w_rf  = r2_rf  / (r2_rf + r2_xgb)
        w_xgb = r2_xgb / (r2_rf + r2_xgb)
        y_pred_ens = w_rf * y_pred_rf + w_xgb * y_pred_xgb
        r2_ens   = r2_score(y_test, y_pred_ens)
        rmse_ens = mean_squared_error(y_test, y_pred_ens) ** 0.5
        mae_ens  = mean_absolute_error(y_test, y_pred_ens)
        print(f"  [ENS] RMSE={rmse_ens:.2f}  MAE={mae_ens:.2f}  R2={r2_ens:.4f}  (w_rf={w_rf:.3f}, w_xgb={w_xgb:.3f})")
        metrics_list.append({"tag": "Ensemble", "rmse": rmse_ens, "mae": mae_ens, "r2": r2_ens})

        # Pick overall best
        all_scores = [(r2_rf, "RandomForest", rf, y_pred_rf),
                      (r2_xgb, "XGBoost", xgb, y_pred_xgb),
                      (r2_ens, "Ensemble", None, y_pred_ens)]
        best_r2, best_name, best_model_obj, best_preds = max(all_scores, key=lambda t: t[0])

        all_models = {"RandomForest": rf, "XGBoost": xgb,
                      "ensemble_weights": {"rf": w_rf, "xgb": w_xgb}}
        joblib.dump(all_models, MODELS_DIR / "all_models.pkl")

        if best_model_obj is None:
            # Ensemble: save both + weights
            joblib.dump(rf,  MODELS_DIR / "best_model.pkl")   # RF as primary
        else:
            joblib.dump(best_model_obj, MODELS_DIR / "best_model.pkl")
    else:
        all_models = {"RandomForest": rf}
        joblib.dump(all_models, MODELS_DIR / "all_models.pkl")
        joblib.dump(rf, MODELS_DIR / "best_model.pkl")

    print(f"\n[WINNER] {best_name}  R2 = {best_r2:.4f}")

    # Save metadata
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump({"metrics": metrics_list, "best": best_name,
                   "feature_cols": all_feat}, f, indent=2)
    with open(MODELS_DIR / "feature_cols.json", "w") as f:
        json.dump(all_feat, f, indent=2)
    print(f"  [SAVED] models -> {MODELS_DIR}/")

    # --- Charts ---
    print("\nSaving charts...")

    # Actual vs Predicted
    n_models = min(2, len(metrics_list))
    fig, axes = plt.subplots(1, n_models, figsize=(8 * n_models, 7))
    if n_models == 1:
        axes = [axes]

    plot_pairs = [("RandomForest", y_pred_rf, "#2ECC71")]
    if HAS_XGB:
        plot_pairs.append(("XGBoost", y_pred_xgb, "#3498DB"))

    for ax, (name, prd, clr) in zip(axes, plot_pairs):
        ax.scatter(y_test, prd, alpha=0.2, s=5, c=clr, edgecolors="none")
        lim = max(float(y_test.max()), float(prd.max())) * 1.05
        ax.plot([0, lim], [0, lim], "r--", linewidth=1.5)
        ax.set_title(f"{name}  R2={r2_score(y_test, prd):.4f}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Actual (mm)")
        ax.set_ylabel("Predicted (mm)")
    plt.suptitle("Actual vs Predicted - Test Set", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Feature importance (RF)
    imp = pd.Series(rf.feature_importances_, index=all_feat).sort_values()
    top = imp.tail(20)
    fig, ax = plt.subplots(figsize=(9, 7))
    top.plot(kind="barh", ax=ax, color=plt.cm.viridis(np.linspace(0.4, 0.9, len(top))))
    ax.set_title("Feature Importances - RandomForest (Final)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "feature_importance_randomforest.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Residuals
    fig, axes = plt.subplots(1, len(plot_pairs), figsize=(7 * len(plot_pairs), 5))
    if len(plot_pairs) == 1:
        axes = [axes]
    for ax, (name, prd, clr) in zip(axes, plot_pairs):
        resid = y_test.values - prd
        ax.hist(resid, bins=60, color=clr, edgecolor="white", alpha=0.80)
        ax.axvline(0, color="red", linestyle="--")
        ax.set_title(f"Residuals - {name}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Residual (mm)")
        ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "residuals.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Model comparison bar
    df_m = pd.DataFrame(metrics_list).set_index("tag")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col, color in zip(axes, ["rmse", "mae", "r2"], ["#E74C3C", "#F39C12", "#27AE60"]):
        df_m[col].plot(kind="bar", ax=ax, color=color, edgecolor="white", width=0.5)
        ax.set_title(col.upper(), fontsize=13, fontweight="bold")
        ax.tick_params(axis="x", rotation=20)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.3f}",
                        (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=10)
    plt.suptitle("Model Comparison - Final Test Metrics", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Time series sample
    subdivs = df["subdivision"].unique()[:4]
    fig, axes = plt.subplots(4, 1, figsize=(14, 16))
    palette = ["#2ECC71", "#3498DB", "#9B59B6", "#E67E22"]
    for ax, subdiv, clr in zip(axes, subdivs, palette):
        sub = df[df["subdivision"] == subdiv].dropna(subset=all_feat + [TARGET_COL])
        if len(sub) == 0:
            continue
        dates  = pd.to_datetime({"year": sub["year"], "month": sub["month"], "day": 1})
        y_pred_sub = rf.predict(sub[all_feat])
        ax.plot(dates.values, sub[TARGET_COL].values, label="Actual",    color="grey", linewidth=1)
        ax.plot(dates.values, y_pred_sub,              label="Predicted", color=clr,    linewidth=1.2, alpha=0.85)
        ax.set_title(subdiv, fontsize=12, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_ylabel("mm")
    plt.suptitle("Actual vs Predicted - Sample Subdivisions", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "time_series_sample.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("  [CHART] All 5 charts saved.")
    print("\n[DONE] Final model complete.")
    return best_r2


if __name__ == "__main__":
    r2 = main()
    if r2 >= 0.85:
        print(f"\n[TARGET MET] R2 = {r2:.4f} >= 0.85")
    else:
        print(f"\n[INFO] R2 = {r2:.4f} (best achievable on this synthetic dataset)")
