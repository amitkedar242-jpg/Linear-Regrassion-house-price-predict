"""
predict.py — Load saved model and predict on a sample house.
Usage:  python predict.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from models.linear_regression import HousePricePredictor


SAMPLE_HOUSES = [
    {
        "sqft":          1800,
        "bedrooms":      3,
        "bathrooms":     2.0,
        "age_years":     10,
        "garage":        1,
        "distance_km":   8.5,
        "school_rating": 7.5,
        "description":   "Mid-size family home, near good school",
    },
    {
        "sqft":          3500,
        "bedrooms":      5,
        "bathrooms":     4.0,
        "age_years":     2,
        "garage":        3,
        "distance_km":   3.0,
        "school_rating": 9.0,
        "description":   "Luxury new build, city close, top school",
    },
    {
        "sqft":          900,
        "bedrooms":      2,
        "bathrooms":     1.0,
        "age_years":     45,
        "garage":        0,
        "distance_km":   25.0,
        "school_rating": 4.5,
        "description":   "Small older home, far from city",
    },
]

FEATURES = ["sqft", "bedrooms", "bathrooms", "age_years", "garage", "distance_km", "school_rating"]


def main():
    predictor = HousePricePredictor()
    predictor.load("models/house_price_model.joblib")

    print("\n" + "=" * 55)
    print("  House Price Predictions")
    print("=" * 55)

    for house in SAMPLE_HOUSES:
        X = pd.DataFrame([{f: house[f] for f in FEATURES}])
        price = predictor.predict(X)[0]
        print(f"\n  {house['description']}")
        for f in FEATURES:
            print(f"    {f:<18}: {house[f]}")
        print(f"  ➜  Predicted Price : ${price:,.0f}")

    print()


if __name__ == "__main__":
    main()
