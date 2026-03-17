"""
House Price Predictor
Uses the California Housing dataset (built into scikit-learn).
Trains Linear Regression and Ridge Regression models, compares them,
and lets you predict a custom house price from the command line.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend — saves plots as PNG files
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

# ── 1. Load Data ─────────────────────────────────────────────────────────────

def load_data():
    print("Loading California Housing dataset...")
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    print(f"  {len(df):,} samples, {len(df.columns)} features")
    return df, data.feature_names, data.target_names[0]


# ── 2. Explore Data ───────────────────────────────────────────────────────────

def explore_data(df):
    print("\n── Dataset Overview ──────────────────────────────")
    print(df.describe().round(2).to_string())

    print("\n── Feature Correlation with Price ────────────────")
    corr = df.corr()['MedHouseVal'].drop('MedHouseVal').sort_values(ascending=False)
    for feat, val in corr.items():
        bar = "█" * int(abs(val) * 20)
        sign = "+" if val > 0 else "-"
        print(f"  {feat:<15} {sign}{bar}  {val:+.3f}")


# ── 3. Preprocess ─────────────────────────────────────────────────────────────

def preprocess(df, feature_names):
    X = df[feature_names]
    y = df['MedHouseVal']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X_train


# ── 4. Train Models ───────────────────────────────────────────────────────────

def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression":  Ridge(alpha=1.0),
    }

    results = {}
    print("\n── Model Training & Evaluation ───────────────────")

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)
        r2   = r2_score(y_test, y_pred)

        results[name] = {"model": model, "y_pred": y_pred, "rmse": rmse, "mae": mae, "r2": r2}

        print(f"\n  {name}")
        print(f"    RMSE : ${rmse * 100_000:,.0f}   (avg prediction error)")
        print(f"    MAE  : ${mae  * 100_000:,.0f}   (mean absolute error)")
        print(f"    R²   : {r2:.4f}          (1.0 = perfect)")

    return results


# ── 5. Plot Results ───────────────────────────────────────────────────────────

def plot_results(y_test, results, feature_names, best_model_obj):
    os.makedirs("plots", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("House Price Predictor — Model Comparison", fontsize=14, fontweight='bold')

    colors = ["#4ade80", "#60a5fa"]
    for ax, (name, res), color in zip(axes, results.items(), colors):
        ax.scatter(y_test, res["y_pred"], alpha=0.3, s=8, color=color)
        lims = [min(y_test.min(), res["y_pred"].min()),
                max(y_test.max(), res["y_pred"].max())]
        ax.plot(lims, lims, 'r--', linewidth=1.5, label="Perfect prediction")
        ax.set_xlabel("Actual Price (×$100k)")
        ax.set_ylabel("Predicted Price (×$100k)")
        ax.set_title(f"{name}\nR²={res['r2']:.4f}  RMSE=${res['rmse']*100_000:,.0f}")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("plots/model_comparison.png", dpi=150, bbox_inches='tight')
    print("\n  Saved → plots/model_comparison.png")

    # Feature importance (coefficients)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    coefs = best_model_obj.coef_
    colors_bar = ["#4ade80" if c > 0 else "#f87171" for c in coefs]
    ax2.barh(feature_names, coefs, color=colors_bar)
    ax2.axvline(0, color='white', linewidth=0.8)
    ax2.set_title("Feature Coefficients (Ridge Regression)", fontweight='bold')
    ax2.set_xlabel("Coefficient value")
    fig2.patch.set_facecolor('#1e293b')
    ax2.set_facecolor('#1e293b')
    ax2.tick_params(colors='white')
    ax2.title.set_color('white')
    ax2.xaxis.label.set_color('white')
    plt.tight_layout()
    plt.savefig("plots/feature_importance.png", dpi=150, bbox_inches='tight')
    print("  Saved → plots/feature_importance.png")
    plt.close('all')


# ── 6. Interactive Predictor ──────────────────────────────────────────────────

FEATURE_DESCRIPTIONS = {
    "MedInc":     ("Median income (in $10,000s)", 3.5, 0.5, 15.0),
    "HouseAge":   ("Median house age (years)",    20.0, 1.0, 52.0),
    "AveRooms":   ("Average rooms per household", 5.0, 1.0, 20.0),
    "AveBedrms":  ("Average bedrooms per household", 1.0, 0.5, 5.0),
    "Population": ("Block population",            1500.0, 3.0, 35682.0),
    "AveOccup":   ("Average household occupancy", 3.0, 1.0, 20.0),
    "Latitude":   ("Latitude (California: 32–42)", 35.0, 32.5, 42.0),
    "Longitude":  ("Longitude (California: -124 to -114)", -119.0, -124.3, -114.3),
}

def predict_custom(model, scaler, feature_names):
    print("\n── Predict Your Own House Price ──────────────────")
    print("  Enter values (press Enter to use defaults)\n")

    values = []
    for feat in feature_names:
        desc, default, lo, hi = FEATURE_DESCRIPTIONS[feat]
        while True:
            raw = input(f"  {feat} — {desc} [{lo}–{hi}, default {default}]: ").strip()
            if raw == "":
                values.append(default)
                break
            try:
                v = float(raw)
                if lo <= v <= hi:
                    values.append(v)
                    break
                else:
                    print(f"    Please enter a value between {lo} and {hi}")
            except ValueError:
                print("    Invalid input — numbers only")

    X_input = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X_input)
    price = model.predict(X_scaled)[0] * 100_000

    print(f"\n  ╔══════════════════════════════════════╗")
    print(f"  ║  Estimated Price: ${price:>14,.0f}  ║")
    print(f"  ╚══════════════════════════════════════╝")
    print(f"  Note: Based on 1990 California census data.\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 52)
    print("   HOUSE PRICE PREDICTOR — ML Demo")
    print("=" * 52)

    df, feature_names, _ = load_data()
    explore_data(df)

    X_train, X_test, y_train, y_test, scaler, _ = preprocess(df, feature_names)
    results = train_models(X_train, X_test, y_train, y_test)

    # Best model = Ridge (comparable to Linear but more stable)
    best = results["Ridge Regression"]["model"]

    print("\n── Generating Plots ──────────────────────────────")
    plot_results(y_test, results, feature_names, best)

    print("\n── Summary ───────────────────────────────────────")
    for name, res in results.items():
        print(f"  {name}: R²={res['r2']:.4f}")

    while True:
        again = input("\nWould you like to predict a custom house price? (y/n): ").strip().lower()
        if again == 'y':
            predict_custom(best, scaler, feature_names)
        else:
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()
