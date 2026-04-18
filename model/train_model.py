"""
=============================================================
FILE: model/train_model.py
PURPOSE: Train the Random Forest model and save it to disk.

📘 CONCEPT: RANDOM FOREST
   Imagine you want to predict if it will rain tomorrow.
   Instead of asking ONE expert (one decision tree),
   you ask 100 experts (100 trees) and take the majority vote.
   That's a Random Forest!

   Each tree is trained on a slightly different random sample
   of the data, making the ensemble (group) more accurate
   and less prone to "memorizing" the training data (overfitting).

📘 REGRESSOR vs CLASSIFIER:
   - Regressor: predicts a NUMBER (e.g., units_sold = 247)
   - Classifier: predicts a CATEGORY (e.g., "Best company = Dalda")

   We use a REGRESSOR here to predict exact units_sold for each
   company, then pick the company with the highest prediction.
=============================================================
"""

import pandas as pd
import numpy as np
import os
import sys
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Add parent directory to path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from script.generate_dataset import generate_dataset
from model.preprocessor     import SalesPreprocessor


# ─────────────────────────────────────────────────────────
# Paths (all saved in the model/ folder)
# ─────────────────────────────────────────────────────────
DATA_PATH         = "script/sales_data.csv"
MODEL_PATH        = "model/random_forest_model.joblib"
PREPROCESSOR_PATH = "model/preprocessor.joblib"


def load_or_generate_data() -> pd.DataFrame:
    """Load CSV if it exists, otherwise generate synthetic data."""
    if os.path.exists(DATA_PATH):
        print(f"📂 Loading existing data from {DATA_PATH}")
        return pd.read_csv(DATA_PATH)
    else:
        print("🔧 Generating synthetic dataset...")
        return generate_dataset(num_records=2000, save_path=DATA_PATH)


def evaluate_model(model, X_test, y_test):
    """
    Compute and print standard regression metrics.

    📘 METRICS EXPLAINED:
       - MAE  (Mean Absolute Error):
           On average, how many units off are our predictions?
           Lower is better.

       - RMSE (Root Mean Squared Error):
           Similar to MAE but penalizes big errors more.
           Lower is better.

       - R²   (R-squared / Coefficient of Determination):
           What % of sales variation does our model explain?
           Closer to 1.0 = better. 0.7+ is generally good.
    """
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print("\n📊 Model Evaluation Metrics:")
    print(f"   MAE  (Mean Absolute Error)  : {mae:.2f} units")
    print(f"   RMSE (Root Mean Sq. Error)  : {rmse:.2f} units")
    print(f"   R²   (Explained Variance)   : {r2:.4f}")

    return {"mae": mae, "rmse": rmse, "r2": r2}


def get_feature_importance(model, feature_names: list):
    """
    Print which features matter most to the model.

    📘 FEATURE IMPORTANCE:
       Random Forest tells us which input features had
       the most influence on the predictions.
       This is great for understanding your model!
    """
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names)
    feat_imp = feat_imp.sort_values(ascending=False)

    print("\n🔍 Feature Importances (top 10):")
    for feat, imp in feat_imp.head(10).items():
        bar = "█" * int(imp * 100)
        print(f"   {feat:<25} {imp:.4f}  {bar}")

    return feat_imp


def train():
    """Main training function — run this to train + save the model."""

    print("=" * 55)
    print("  🌲 Random Forest Training Pipeline")
    print("=" * 55)

    # ── 1. Load Data ──────────────────────────────────────
    df = load_or_generate_data()
    print(f"\n📋 Dataset shape: {df.shape}")

    # ── 2. Preprocess ─────────────────────────────────────
    preprocessor = SalesPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)

    # ── 3. Train Random Forest ────────────────────────────
    print("\n🌲 Training Random Forest Regressor...")
    print("   (This may take a minute...)")

    model = RandomForestRegressor(
        n_estimators=200,      # 200 trees in the forest
        max_depth=15,          # Each tree can be at most 15 levels deep
        min_samples_split=5,   # Need ≥5 samples to split a node
        min_samples_leaf=2,    # Each leaf must have ≥2 samples
        max_features="sqrt",   # Each split considers √(n_features) features
        random_state=42,       # For reproducibility
        n_jobs=-1,             # Use all CPU cores for speed
        oob_score=True,        # Out-of-bag score (free validation estimate)
    )

    model.fit(X_train, y_train)
    print(f"✅ Training complete!")
    print(f"   OOB Score (free validation): {model.oob_score_:.4f}")

    # ── 4. Evaluate ───────────────────────────────────────
    metrics = evaluate_model(model, X_test, y_test)

    # ── 5. Feature Importance ─────────────────────────────
    get_feature_importance(model, preprocessor.feature_columns)

    # ── 6. Save Model & Preprocessor ─────────────────────
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    preprocessor.save(PREPROCESSOR_PATH)

    print(f"\n💾 Model saved      : {MODEL_PATH}")
    print(f"💾 Preprocessor saved: {PREPROCESSOR_PATH}")
    print("\n🎉 Training pipeline complete!")

    return model, preprocessor, metrics


# ─────────────────────────────────────────────────────────
# Run directly: python model/train_model.py
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
