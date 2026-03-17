# House Price Predictor — Machine Learning

A supervised machine learning project that predicts California house prices using Linear Regression and Ridge Regression. Compares model performance and generates visualizations.

## Features

- Loads the California Housing dataset (built into scikit-learn — no download needed)
- Exploratory data analysis with correlation analysis
- Feature scaling with StandardScaler
- Trains and compares two models: Linear Regression vs Ridge Regression
- Evaluates with RMSE, MAE, and R² metrics
- Saves plots: actual vs predicted scatter, feature coefficients
- Interactive CLI to predict a custom house price

## Tech Stack

- Python 3
- scikit-learn — ML models, dataset, preprocessing, metrics
- pandas — data manipulation
- numpy — numerical operations
- matplotlib — visualizations

## How to Run

```bash
pip install -r requirements.txt
python house_price_predictor.py
```

## ML Concepts Covered

| Concept | Description |
|---------|-------------|
| Linear Regression | Fits a line through data to minimize squared error |
| Ridge Regression | Linear regression + L2 regularization to prevent overfitting |
| Train/Test Split | 80% training, 20% testing to evaluate generalization |
| Feature Scaling | StandardScaler: zero mean, unit variance |
| RMSE | Root Mean Squared Error — average prediction error in $ |
| MAE | Mean Absolute Error — average absolute deviation |
| R² Score | 0–1; how much variance the model explains (1.0 = perfect) |
| Feature Correlation | Pearson correlation shows which features most affect price |

## Sample Output

```
── Model Training & Evaluation ───────────────────
  Linear Regression
    RMSE : $72,850   (avg prediction error)
    MAE  : $53,200   (mean absolute error)
    R²   : 0.6063    (1.0 = perfect)

  Ridge Regression
    RMSE : $72,840
    MAE  : $53,180
    R²   : 0.6064
```

## Dataset

California Housing dataset (1990 census) — built into scikit-learn.
20,640 samples. Features: median income, house age, avg rooms, population, coordinates.

## Plots Generated

- `plots/model_comparison.png` — Actual vs Predicted scatter for both models
- `plots/feature_importance.png` — Ridge regression coefficients per feature

## What I Learned

- Supervised regression workflow end-to-end
- Why feature scaling matters for gradient-based models
- Ridge regression as a regularized alternative to linear regression
- Interpreting RMSE, MAE, and R² for regression tasks
- matplotlib visualization for ML results
