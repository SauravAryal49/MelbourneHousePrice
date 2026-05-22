# Melbourne Housing Price Predictor 🏠

A Streamlit web application that predicts Melbourne residential property prices
using three trained ML regression models.

## Models included
| Model | CV R² | CV MAE |
|-------|-------|--------|
| XGBoost (primary) | ~0.87 | ~$78,000 |
| Random Forest      | ~0.83 | ~$85,000 |
| Ridge Regression   | ~0.62 | ~$140,000 |

Trained on 162 listings across **Richmond**, **Brunswick**, and **St Kilda**
(January 2023 – March 2024).

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

The app will open at http://localhost:8501

## Files
```
app.py              ← Streamlit application
model_xgb.pkl       ← Trained XGBoost pipeline
model_rf.pkl        ← Trained Random Forest pipeline
model_ridge.pkl     ← Trained Ridge Regression pipeline
meta.pkl            ← Feature column metadata
requirements.txt    ← Python dependencies
```

## Features
- **Sidebar inputs**: suburb, property type, bedrooms/bathrooms, sizes, location metrics
- **Primary prediction** with ±CI confidence range
- **All 3 model estimates** side by side
- **Ensemble average** across all models
- **Price sensitivity analysis** — vary any feature and see how price responds
- **vs Suburb Median** comparison

## Deploy to Streamlit Cloud
1. Push files to a GitHub repo
2. Visit https://share.streamlit.io → New app → select your repo
3. Set main file path to `app.py` → Deploy
