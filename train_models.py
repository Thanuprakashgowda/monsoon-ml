"""
train_models.py
---------------
Trains RandomForestRegressor and XGBoostRegressor on Indian rainfall data.
Uses TimeSeriesSplit for CV + GridSearchCV for tuning.
Evaluates on 80/20 chronological split.
Saves best model to models/best_model.pkl
All print strings are pure ASCII for Windows cp1252 compatibility.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARN] XGBoost not found - skipping XGBRegressor.")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROC_PATH  = Path("data/processed.csv")
MODELS_DIR = Path("models")
CHARTS_DIR = Path("charts")
MODELS_DIR.mkdir(exist_ok=True)
CHARTS_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    "lat", "lon", "year", "month", "subdiv_enc",
    "rainfall_mm",
    "lag_1", "lag_2", "lag_3",
    "roll_3_mean", "roll_3_std", "roll_6_mean", "roll_6_std",
    "same_month_ly",
    "month_sin", "month_cos",
    "is_monsoon", "is_post_monsoon", "is_winter", "is_summer",
    "year_norm",
]
TARGET_COL = "target"


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------
def make_metrics(y_true, y_pred, tag=""):
    mse  = mean_squared_error(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    rmse = mse ** 0.5
    print(f"  [{tag}] RMSE={rmse:.2f}  MAE={mae:.2f}  R2={r2:.4f}")
    return {"tag": tag, "rmse": rmse, "mae": mae, "r2": r2}


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------
def load_data():
    df = pd.read_csv(PROC_PATH)
    df = df.sort_values(["year", "month", "subdivision"]).reset_index(drop=True)
    X  = df[FEATURE_COLS].copy()
    y  = df[TARGET_COL].copy()
    split = int(len(df) * 0.8)
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:], df


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------
def build_rf(X_train, y_train):
    print("\n--- RandomForestRegressor ---")
    tscv = TimeSeriesSplit(n_splits=5)
    param_grid = {
        "n_estimators":     [200, 400],
        "max_depth":        [None, 20],
        "min_samples_leaf": [2, 4],
        "max_features":     ["sqrt", 0.5],
    }
    gs = GridSearchCV(
        RandomForestRegressor(n_jobs=-1, random_state=42),
        param_grid, cv=tscv, scoring="r2", n_jobs=-1, verbose=0
    )
    gs.fit(X_train, y_train)
    print(f"  Best params: {gs.best_params_}  |  CV R2={gs.best_score_:.4f}")
    return gs.best_estimator_


def build_xgb(X_train, y_train):
    print("\n--- XGBoostRegressor ---")
    tscv = TimeSeriesSplit(n_splits=5)
    param_grid = {
        "n_estimators":     [300, 500],
        "max_depth":        [5, 7],
        "learning_rate":    [0.05, 0.1],
        "subsample":        [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }
    gs = GridSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1, verbosity=0, tree_method="hist"),
        param_grid, cv=tscv, scoring="r2", n_jobs=-1, verbose=0
    )
    gs.fit(X_train, y_train)
    print(f"  Best params: {gs.best_params_}  |  CV R2={gs.best_score_:.4f}")
    return gs.best_estimator_


# ---------------------------------------------------------------------------
# Plotting functions (all labels use safe chars for saved PNGs)
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted(y_test, preds_dict):
    n = len(preds_dict)
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 7))
    if n == 1:
        axes = [axes]
    palette = {"RandomForest": "#2ECC71", "XGBoost": "#3498DB"}
    for ax, (name, y_pred) in zip(axes, preds_dict.items()):
        color = palette.get(name, "#9B59B6")
        ax.scatter(y_test, y_pred, alpha=0.25, s=6, c=color, edgecolors="none")
        lim = max(float(y_test.max()), float(y_pred.max())) * 1.05
        ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Perfect fit")
        r2 = r2_score(y_test, y_pred)
        ax.set_title(f"{name}\nR2 = {r2:.4f}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Actual Rainfall (mm)")
        ax.set_ylabel("Predicted Rainfall (mm)")
        ax.legend()
    plt.suptitle("Actual vs Predicted - Test Set", fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [CHART] Saved actual_vs_predicted.png")


def plot_feature_importance(model, feature_names, model_name="Model"):
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    top = imp.tail(20)
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.viridis(np.linspace(0.4, 0.9, len(top)))
    top.plot(kind="barh", ax=ax, color=colors)
    ax.set_title(f"Feature Importances - {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fname = f"feature_importance_{model_name.replace(' ', '_').lower()}.png"
    plt.savefig(CHARTS_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [CHART] Saved {fname}")


def plot_residuals(y_test, preds_dict):
    n = len(preds_dict)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, (name, y_pred) in zip(axes, preds_dict.items()):
        resid = y_test.values - y_pred
        ax.hist(resid, bins=60, color="#5DADE2", edgecolor="white", alpha=0.85)
        ax.axvline(0, color="red", linestyle="--")
        ax.set_title(f"Residuals - {name}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Residual (mm)")
        ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "residuals.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [CHART] Saved residuals.png")


def plot_metrics_comparison(metrics_list):
    df_m = pd.DataFrame(metrics_list).set_index("tag")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col, color in zip(axes,
                               ["rmse", "mae", "r2"],
                               ["#E74C3C", "#F39C12", "#27AE60"]):
        df_m[col].plot(kind="bar", ax=ax, color=color, edgecolor="white", width=0.5)
        ax.set_title(col.upper(), fontsize=13, fontweight="bold")
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=20)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.3f}",
                        (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=10)
    plt.suptitle("Model Comparison - Test Metrics", fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [CHART] Saved model_comparison.png")


def plot_time_series_sample(df, best_model, feature_cols, n_subdivs=4):
    subdivs = df["subdivision"].unique()[:n_subdivs]
    fig, axes = plt.subplots(n_subdivs, 1, figsize=(14, 4 * n_subdivs))
    palette = ["#2ECC71", "#3498DB", "#9B59B6", "#E67E22"]

    for ax, subdiv, color in zip(axes, subdivs, palette):
        sub = df[df["subdivision"] == subdiv].dropna(subset=feature_cols + ["target"])
        X_sub  = sub[feature_cols]
        y_sub  = sub["target"]
        dates  = pd.to_datetime({"year": sub["year"], "month": sub["month"], "day": 1})
        y_pred = best_model.predict(X_sub)
        ax.plot(dates.values, y_sub.values,  label="Actual",    color="grey",  linewidth=1)
        ax.plot(dates.values, y_pred,         label="Predicted", color=color,   linewidth=1.2, alpha=0.85)
        ax.set_title(subdiv, fontsize=12, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_ylabel("mm")
    plt.suptitle("Actual vs Predicted Rainfall - Sample Subdivisions", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "time_series_sample.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [CHART] Saved time_series_sample.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  INDIA RAINFALL - MODEL TRAINING PIPELINE")
    print("=" * 60)

    X_train, X_test, y_train, y_test, df = load_data()
    print(f"\nTrain size: {len(X_train):,}  | Test size: {len(X_test):,}")

    models       = {}
    preds        = {}
    metrics_list = []

    # Random Forest
    rf = build_rf(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    models["RandomForest"] = rf
    preds["RandomForest"]  = y_pred_rf
    metrics_list.append(make_metrics(y_test, y_pred_rf, "RandomForest"))

    # XGBoost
    if HAS_XGB:
        xgb = build_xgb(X_train, y_train)
        y_pred_xgb = xgb.predict(X_test)
        models["XGBoost"] = xgb
        preds["XGBoost"]  = y_pred_xgb
        metrics_list.append(make_metrics(y_test, y_pred_xgb, "XGBoost"))

    # Select best
    best_name  = max(metrics_list, key=lambda d: d["r2"])["tag"]
    best_model = models[best_name]
    best_r2    = next(m["r2"] for m in metrics_list if m["tag"] == best_name)
    print(f"\n[BEST] Best model: {best_name}  (R2={best_r2:.4f})")

    # Save artefacts
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
    joblib.dump(models,     MODELS_DIR / "all_models.pkl")
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump({"metrics": metrics_list, "best": best_name,
                   "feature_cols": FEATURE_COLS}, f, indent=2)
    print(f"  [SAVED] models -> {MODELS_DIR}/")

    # Generate charts
    print("\nGenerating evaluation charts...")
    plot_actual_vs_predicted(y_test, preds)
    plot_feature_importance(best_model, FEATURE_COLS, best_name)
    plot_residuals(y_test, preds)
    plot_metrics_comparison(metrics_list)
    plot_time_series_sample(df, best_model, FEATURE_COLS)

    print("\n[DONE] Training complete. All artefacts saved.")
    return models, metrics_list


if __name__ == "__main__":
    main()
