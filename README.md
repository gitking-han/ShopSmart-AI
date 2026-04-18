# 🛒 ShopSmart AI — ML Product Decision Support System

> **Semester 4 BSCS Project** — Helps shopkeepers decide which company's product to stock based on area, season, and market conditions.

---

## 📁 Project Structure

```
shopkeeper_ml/
│
├── data/
│   ├── generate_dataset.py     ← Creates 2,000-row synthetic CSV
│   └── sales_data.csv          ← Generated dataset (auto-created)
│
├── model/
│   ├── preprocessor.py         ← Cleans, encodes, scales data
│   ├── train_model.py          ← Trains Random Forest, saves model
│   ├── predictor.py            ← Loads model, makes predictions
│   ├── random_forest_model.joblib  ← Saved model (auto-created)
│   └── preprocessor.joblib     ← Saved preprocessor (auto-created)
│
├── frontend/
│   └── app.py                  ← Streamlit web UI
│
├── requirements.txt            ← Python dependencies
├── setup_and_run.py            ← One-click setup script
└── README.md                   ← This file
```

---

## 🚀 How to Run

### Option A — One Command (Easiest)
```bash
cd shopkeeper_ml
pip install -r requirements.txt
python setup_and_run.py
```

### Option B — Step by Step
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic dataset
python data/generate_dataset.py

# 3. Train the Random Forest model
python model/train_model.py

# 4. Launch the web app
streamlit run frontend/app.py
```

The app will open at: **http://localhost:8501**

---

## 🧠 How the ML Pipeline Works

```
Raw Data (CSV)
     │
     ▼
[preprocessor.py]
  ┌─────────────────────────────────┐
  │ 1. Clean (drop dups, fix nulls) │
  │ 2. Label Encode text columns    │
  │ 3. StandardScale numeric cols   │
  │ 4. Train/Test Split 80/20       │
  └─────────────────────────────────┘
     │
     ▼
[train_model.py]
  ┌─────────────────────────────────┐
  │  RandomForestRegressor          │
  │  n_estimators = 200 trees       │
  │  Trained on X_train/y_train     │
  │  Evaluated on X_test/y_test     │
  └─────────────────────────────────┘
     │
     ▼
  model saved with joblib
     │
     ▼
[predictor.py]
  ┌─────────────────────────────────┐
  │  For each company in category:  │
  │    → preprocess input           │
  │    → model.predict(X)           │
  │  Sort by predicted units_sold   │
  │  Return ranked recommendations  │
  └─────────────────────────────────┘
     │
     ▼
[frontend/app.py]
  Streamlit UI displays results
```

---

## 📊 Dataset Features

| Feature | Type | Description |
|---|---|---|
| region | Categorical | Shop location (JBD, Lahore...) |
| product_category | Categorical | Type of product |
| company | Categorical | Brand name |
| season | Categorical | Time of year |
| price | Numeric | Selling price in PKR |
| discount_percent | Numeric | Promotional discount % |
| shelf_position | Categorical | Product placement in store |
| store_size | Categorical | Size of the shop |
| population_density | Categorical | Area's population density |
| competitor_count | Numeric | Nearby competing shops |
| marketing_spend | Numeric | Monthly ad budget |
| **units_sold** | **Target** | **Units sold per month** |

---

## 🌲 Why Random Forest?

| Feature | Benefit |
|---|---|
| Ensemble of 200 trees | More accurate than a single tree |
| Handles mixed data types | Works with both numbers and categories |
| Feature importance | Tells you WHICH factors matter most |
| Robust to outliers | Doesn't break with extreme values |
| No need for much tuning | Works well out of the box |

---

## 📈 Expected Model Performance

After training on 2,000 records:
- **R² Score**: ~0.82–0.88 (model explains 82–88% of sales variance)
- **MAE**: ~15–25 units
- **RMSE**: ~20–35 units

---

## 🔮 Future Enhancements

- [ ] Add real sales data from actual shops
- [ ] Add XGBoost / LightGBM for comparison
- [ ] Add analytics dashboard (sales trends over time)
- [ ] Add inventory recommendation (how much to order)
- [ ] Deploy to Streamlit Cloud or a VPS
- [ ] Add user login per shopkeeper
- [ ] Add SHAP values for model explainability

---

## 👨‍💻 Built With

- **Python 3.10+**
- **scikit-learn** — Random Forest ML
- **pandas + numpy** — Data manipulation
- **Streamlit** — Web frontend
- **Plotly** — Interactive charts
- **joblib** — Model persistence

---

*Semester 4 BSCS Machine Learning Project*
