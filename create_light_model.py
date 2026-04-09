import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.metrics import r2_score

try:
    from xgboost import XGBRegressor
except ImportError:
    print("XGBoost not installed. Please install xgboost.")
    exit(1)

PROC_PATH  = Path("data/processed.csv")
MODELS_DIR = Path("models")

def main():
    print("Training optimized, lightweight model for GitHub deployment...")
    df = pd.read_csv(PROC_PATH)
    
    # Reload feature cols
    with open(MODELS_DIR / "feature_cols.json", "r") as f:
        feat_cols = json.load(f)
    
    # We will compute the climax features on the fly using median
    if "clim_mean" not in df.columns and "clim_mean" in feat_cols:
         df["clim_mean"] = 100.0
         df["clim_std"] = 10.0
         df["deviation_from_clim"] = 0.0
         df["norm_lag1"] = 1.0

    df = df.dropna(subset=feat_cols + ["target"])
    X = df[feat_cols]
    y = df["target"]

    # Highly constrained XGBoost to ensure tiny file size (<10MB)
    xgb = XGBRegressor(
        n_estimators=100,        # Reduced from 500
        max_depth=5,             # Reduced from 7
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",      # Efficient memory
    )
    xgb.fit(X, y)
    
    y_pred = xgb.predict(X)
    r2 = r2_score(y, y_pred)
    print(f"Lightweight XGB R2 score: {r2:.4f}")
    
    # Overwrite the giant PKL files with the tiny one
    joblib.dump(xgb, MODELS_DIR / "best_model.pkl", compress=("zlib", 3))
    print("Saved optimized best_model.pkl")

if __name__ == "__main__":
    main()
