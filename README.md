# 🏠 House Price Predictor — Linear Regression

> A clean, end-to-end Machine Learning project demonstrating Linear Regression for house price prediction. Built to showcase production-ready ML code structure, data pipelines, model evaluation, and visualization.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| R² Score | **0.879** |
| RMSE | $20,532 |
| MAE | $17,216 |
| Cross-Val R² | 0.853 ± 0.025 |

![Actual vs Predicted](static/actual_vs_predicted.png)

---

## 🗂 Project Structure

```
linear-regression-ml/
│
├── data/
│   ├── data_utils.py        # Data generation & loading
│   └── house_prices.csv     # Generated dataset (500 samples)
│
├── models/
│   ├── linear_regression.py # Core model class (train/predict/save/load)
│   └── house_price_model.joblib  # Saved trained model
│
├── static/
│   ├── visualize.py              # All plot generation
│   ├── correlation_heatmap.png
│   ├── feature_distributions.png
│   ├── actual_vs_predicted.png
│   └── feature_importance.png
│
├── tests/
│   └── test_model.py        # 11 unit tests with pytest
│
├── train.py                 # Full training pipeline
├── predict.py               # Inference on new data
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/linear-regression-ml.git
cd linear-regression-ml
pip install -r requirements.txt

# 2. Train the model (generates data + plots + saves model)
python train.py

# 3. Run predictions on sample houses
python predict.py

# 4. Run all tests
python -m pytest tests/ -v
```

---

## 🧩 Features

| Feature | Description |
|---------|-------------|
| `sqft` | Total square footage |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `age_years` | Age of the house |
| `garage` | Garage spaces (0–3) |
| `distance_km` | Distance to city centre |
| `school_rating` | Nearby school rating (1–10) |

---

## 📈 Visualizations

### Feature Correlation Heatmap
![Correlation](static/correlation_heatmap.png)

### Feature Distributions
![Distributions](static/feature_distributions.png)

### Feature Importance (Coefficients)
![Coefficients](static/feature_importance.png)

---

## 🏗 Architecture

```
Raw Data
   ↓
StandardScaler (fit on train only)
   ↓
LinearRegression (scikit-learn)
   ↓
Evaluation: R², MAE, RMSE, 5-fold CV
   ↓
Saved Model (joblib)
   ↓
Inference via predict.py
```

---

## 💡 Key ML Concepts Demonstrated

- **Train/Test Split** (80/20) to evaluate generalization
- **Feature Scaling** with `StandardScaler` (prevents data leakage)
- **Cross-Validation** (5-fold) for robust performance estimates
- **Coefficient Analysis** to interpret model decisions
- **Residual Plots** to check regression assumptions
- **Model Persistence** with joblib

---

## 🧪 Tests

```
11 passed in 1.28s ✅

TestDataGeneration::test_shape
TestDataGeneration::test_no_nulls
TestDataGeneration::test_price_positive
TestDataGeneration::test_feature_ranges
TestModel::test_train_returns_metrics
TestModel::test_r2_reasonable
TestModel::test_predict_shape
TestModel::test_predict_is_finite
TestModel::test_coefficients_dataframe
TestModel::test_untrained_raises
TestModel::test_save_load
```

---

## 🛠 Tech Stack

- **Python 3.10+**
- **scikit-learn** — Model & evaluation
- **pandas / numpy** — Data handling
- **matplotlib / seaborn** — Visualizations
- **joblib** — Model persistence
- **pytest** — Testing

---

## 📬 Contact

Made by **[Your Name]** · [LinkedIn](https://linkedin.com/in/yourprofile) · [GitHub](https://github.com/yourusername)
