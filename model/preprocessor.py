"""
=============================================================
FILE: model/preprocessor.py
PURPOSE: Clean and transform raw data into a format that
         the ML model can understand.

📘 CONCEPT FOR BEGINNERS:
   ML models only understand NUMBERS. But our data has text
   like "Lahore", "Cooking Oil", "Dalda". We need to convert
   everything to numbers. That's what this file does.

   Think of it like translating Urdu → English before feeding
   text to an English-only computer program.
=============================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os


class SalesPreprocessor:
    """
    Handles all data cleaning and transformation steps.

    📘 WHY A CLASS?
       We wrap everything in a class so we can:
       1. Train the preprocessor on training data
       2. Save it to disk
       3. Load it later and apply the SAME transformations
          to new user inputs (very important!)
    """

    def __init__(self):
        # We create one LabelEncoder per categorical column
        # LabelEncoder converts: "Lahore" → 3, "Karachi" → 1, etc.
        self.label_encoders = {}

        # StandardScaler normalizes numbers to mean=0, std=1
        # Helps some ML algorithms converge faster
        self.scaler = StandardScaler()

        # Store column names so we know the expected input format
        self.feature_columns = None
        self.categorical_columns = [
            "region", "product_category", "company",
            "season", "shelf_position", "store_size",
            "population_density"
        ]
        self.numeric_columns = [
            "price", "discount_percent",
            "competitor_count", "marketing_spend"
        ]

        self.is_fitted = False  # Track if we've trained the preprocessor

    # ────────────────────────────────────────────────
    # STEP 1: Clean the data
    # ────────────────────────────────────────────────
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values and obvious errors.

        📘 MISSING VALUES:
           - For numbers: fill with the median (middle value)
             We use median instead of mean because it's more
             robust to extreme outliers.
           - For text/categories: fill with the most common value (mode)
        """
        df = df.copy()  # Never modify the original DataFrame!

        # Fill missing numeric values with median
        for col in self.numeric_columns:
            if col in df.columns:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)

        # Fill missing categorical values with mode (most common)
        for col in self.categorical_columns:
            if col in df.columns:
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)

        # Remove duplicates
        df = df.drop_duplicates()

        # Remove rows with extreme outliers in units_sold (if present)
        if "units_sold" in df.columns:
            q_low  = df["units_sold"].quantile(0.01)
            q_high = df["units_sold"].quantile(0.99)
            df = df[(df["units_sold"] >= q_low) & (df["units_sold"] <= q_high)]

        return df

    # ────────────────────────────────────────────────
    # STEP 2: Encode categorical (text) columns
    # ────────────────────────────────────────────────
    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Convert text columns to numbers using Label Encoding.

        📘 LABEL ENCODING EXAMPLE:
           Original:   ["Lahore", "Karachi", "Lahore", "JBD"]
           Encoded:    [2,        1,         2,        0   ]

        Parameters:
            df (DataFrame): Input data
            fit (bool): If True, LEARN the encoding from this data.
                        If False, APPLY previously learned encoding.
                        → Use fit=True for training data
                        → Use fit=False for new prediction inputs
        """
        df = df.copy()

        for col in self.categorical_columns:
            if col not in df.columns:
                continue

            if fit:
                # Create a new encoder and learn the mapping
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le  # Save it!
            else:
                # Use the already-learned mapping
                le = self.label_encoders[col]
                # Handle unseen labels gracefully
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0]
                    if x in le.classes_
                    else -1  # -1 for unknown categories
                )

        return df

    # ────────────────────────────────────────────────
    # STEP 3: Scale numeric columns
    # ────────────────────────────────────────────────
    def scale_numerics(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Normalize numeric columns so they're on the same scale.

        📘 WHY SCALE?
           If price = 1500 and competitor_count = 5,
           the model might think price is 300x more important
           just because the number is bigger. Scaling fixes this.

           After scaling, all values are roughly between -3 and +3.
        """
        df = df.copy()

        cols_to_scale = [c for c in self.numeric_columns if c in df.columns]

        if fit:
            df[cols_to_scale] = self.scaler.fit_transform(df[cols_to_scale])
        else:
            df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])

        return df

    # ────────────────────────────────────────────────
    # MAIN: Full pipeline
    # ────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame):
        """
        Run the entire preprocessing pipeline on training data.
        Returns: (X_train, X_test, y_train, y_test)

        📘 TRAIN-TEST SPLIT:
           We hide 20% of data from the model during training.
           After training, we test on that hidden data to see
           how well the model generalizes to NEW data.
           This simulates real-world usage.
        """
        # Clean
        df = self.clean(df)
        print(f"✅ Cleaned data: {len(df)} rows remaining")

        # Separate features (X) and target (y)
        # 📘 X = inputs (what we know), y = output (what we predict)
        feature_cols = self.categorical_columns + self.numeric_columns
        self.feature_columns = [c for c in feature_cols if c in df.columns]

        X = df[self.feature_columns].copy()
        y = df["units_sold"].copy()

        # Encode & Scale
        X = self.encode_categoricals(X, fit=True)
        X = self.scale_numerics(X, fit=True)

        self.is_fitted = True

        # Train/test split — 80% train, 20% test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print(f"✅ Train size: {len(X_train)} | Test size: {len(X_test)}")
        return X_train, X_test, y_train, y_test

    def transform_single(self, input_dict: dict) -> pd.DataFrame:
        """
        Transform a SINGLE prediction input (from the UI).

        Parameters:
            input_dict: e.g. {"region": "JBD", "company": "Dalda", ...}

        Returns:
            DataFrame with one row, ready for model.predict()
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor not fitted yet. Train first!")

        # Convert dict to single-row DataFrame
        df = pd.DataFrame([input_dict])

        # Fill any missing columns with sensible defaults
        for col in self.numeric_columns:
            if col not in df.columns:
                df[col] = 0.0

        df = self.encode_categoricals(df, fit=False)
        df = self.scale_numerics(df, fit=False)

        return df[self.feature_columns]

    # ────────────────────────────────────────────────
    # Save & Load
    # ────────────────────────────────────────────────
    def save(self, path: str):
        """Save preprocessor to disk using joblib."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        print(f"✅ Preprocessor saved: {path}")

    @staticmethod
    def load(path: str) -> "SalesPreprocessor":
        """Load a saved preprocessor from disk."""
        obj = joblib.load(path)
        print(f"✅ Preprocessor loaded: {path}")
        return obj
