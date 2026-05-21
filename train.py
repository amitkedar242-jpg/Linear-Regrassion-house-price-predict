"""
train.py — Run full ML pipeline: generate data → train → evaluate → visualize → save
Usage:  python train.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from data.data_utils import generate_house_data, save_dataset, get_features_target
from models.linear_regression import HousePricePredictor
from static.visualize import (
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_actual_vs_predicted,
    plot_feature_importance,
)
from sklearn.model_selection import train_test_split
import numpy as np


def main():
    print("=" * 55)
    print("  House Price Linear Regression — Training Pipeline")
    print("=" * 55)

    # 1. Data
    print("\n[1/5] Generating dataset …")
    df = generate_house_data(n_samples=500)
    save_dataset(df)
    print(df.describe().to_string())

    # 2. EDA plots
    print("\n[2/5] Generating EDA plots …")
    plot_correlation_heatmap(df)
    plot_feature_distributions(df)

    # 3. Train
    print("\n[3/5] Training model …")
    X, y = get_features_target(df)
    predictor = HousePricePredictor()
    metrics = predictor.train(X, y)

    print("\n  ┌─── Evaluation Metrics ──────────────────┐")
    for k, v in metrics.items():
        print(f"  │  {k:<20}: {v}")
    print("  └─────────────────────────────────────────┘")

    # 4. Prediction plots
    print("\n[4/5] Generating prediction plots …")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = predictor.predict(X_test)
    plot_actual_vs_predicted(y_test, y_pred)

    coef_df = predictor.get_coefficients()
    print("\n  Feature Coefficients:\n", coef_df.to_string(index=False))
    plot_feature_importance(coef_df)

    # 5. Save
    print("\n[5/5] Saving model …")
    predictor.save("models/house_price_model.joblib")

    print("\n✅  Pipeline complete. Check static/ for plots.\n")


if __name__ == "__main__":
    main()
