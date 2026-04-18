"""
=============================================================
FILE: model/predictor.py
PURPOSE: Load the trained model and make predictions.

📘 CONCEPT:
   This is the "inference" module — it takes user inputs
   from the UI, preprocesses them, runs them through the
   trained model, and returns a ranking of companies.

   The key insight: we run the model ONCE PER COMPANY for
   the same region/category/conditions, then rank them by
   predicted sales. The top company is the recommendation!
=============================================================
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.preprocessor import SalesPreprocessor

# Paths
MODEL_PATH        = "model/random_forest_model.joblib"
PREPROCESSOR_PATH = "model/preprocessor.joblib"

# Product → Companies mapping (must match the training data)
COMPANIES_BY_CATEGORY = {
    "Cooking Oil":  ["Dalda", "Sufi", "Habib", "Eva"],
    "Flour":        ["Saaf", "Sunehri", "Gold Medal", "Diamond"],
    "Sugar":        ["JDW", "AlArabia", "Shakarganj", "Hamza"],
    "Rice":         ["Guard", "Kernel", "PureFood", "National"],
    "Spices":       ["National", "Shan", "Mehran", "Lal Mirch"],
    "Tea":          ["Lipton", "Supreme", "Tapal", "Vital"],
    "Biscuits":     ["LU", "EBM", "Peek Freans", "Bisconni"],
    "Soap":         ["Lifebuoy", "Surf", "Ariel", "Rin"],
}

# All available regions (shown in UI dropdowns)
AVAILABLE_REGIONS = [
    "JBD", "Lahore", "Karachi", "Peshawar",
    "Multan", "Faisalabad", "Rawalpindi", "Quetta"
]


class SalesPredictor:
    """
    Loads the trained model and preprocessor, and exposes
    a simple predict() method for the frontend to call.
    """

    def __init__(self):
        self.model        = None
        self.preprocessor = None
        self._load()

    def _load(self):
        """Load model and preprocessor from disk."""
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at '{MODEL_PATH}'. "
                f"Please run: python model/train_model.py"
            )
        if not os.path.exists(PREPROCESSOR_PATH):
            raise FileNotFoundError(
                f"Preprocessor not found at '{PREPROCESSOR_PATH}'. "
                f"Please run: python model/train_model.py"
            )

        self.model        = joblib.load(MODEL_PATH)
        self.preprocessor = SalesPreprocessor.load(PREPROCESSOR_PATH)
        print("✅ Model and Preprocessor loaded successfully.")

    def predict_best_company(
        self,
        region:             str,
        product_category:   str,
        season:             str,
        price:              float,
        discount_percent:   float,
        shelf_position:     str,
        store_size:         str,
        population_density: str,
        competitor_count:   int,
        marketing_spend:    float,
    ) -> dict:
        """
        For a given set of conditions, predict which company
        will have the highest expected sales.

        📘 HOW IT WORKS:
           We run the model for EACH company under the same
           conditions. Whichever company gets the highest
           predicted units_sold wins!

        Returns:
            dict with keys:
                - 'ranking': list of (company, predicted_units) sorted desc
                - 'best_company': name of top company
                - 'best_units': predicted units for the top company
                - 'confidence': how much better the top is vs average
        """
        companies = COMPANIES_BY_CATEGORY.get(product_category, [])
        if not companies:
            raise ValueError(f"Unknown product category: {product_category}")

        results = {}

        for company in companies:
            # Build input dict for this company
            input_data = {
                "region":             region,
                "product_category":   product_category,
                "company":            company,
                "season":             season,
                "price":              price,
                "discount_percent":   discount_percent,
                "shelf_position":     shelf_position,
                "store_size":         store_size,
                "population_density": population_density,
                "competitor_count":   competitor_count,
                "marketing_spend":    marketing_spend,
            }

            # Transform single input using the preprocessor
            X = self.preprocessor.transform_single(input_data)

            # Predict units sold
            predicted_units = self.model.predict(X)[0]
            results[company] = max(0, round(predicted_units))

        # Sort companies by predicted units (descending)
        ranking = sorted(results.items(), key=lambda x: x[1], reverse=True)

        best_company, best_units = ranking[0]
        avg_units = np.mean(list(results.values()))

        # Confidence: how much better is the best vs average? (%)
        confidence = ((best_units - avg_units) / avg_units * 100) if avg_units > 0 else 0

        return {
            "ranking":      ranking,
            "best_company": best_company,
            "best_units":   best_units,
            "confidence":   round(confidence, 1),
            "all_predictions": results,
        }


# ─────────────────────────────────────────────────────────
# Quick test: python model/predictor.py
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    predictor = SalesPredictor()

    result = predictor.predict_best_company(
        region             = "JBD",
        product_category   = "Cooking Oil",
        season             = "Winter",
        price              = 350.0,
        discount_percent   = 10.0,
        shelf_position     = "Eye Level",
        store_size         = "Medium",
        population_density = "High",
        competitor_count   = 3,
        marketing_spend    = 5000.0,
    )

    print("\n🏆 Prediction Result:")
    print(f"   Best Company : {result['best_company']}")
    print(f"   Predicted Sales : {result['best_units']} units")
    print(f"   Confidence   : +{result['confidence']}% above average")
    print("\n📊 Full Ranking:")
    for rank, (company, units) in enumerate(result["ranking"], 1):
        print(f"   #{rank} {company:<15} → {units} units")
