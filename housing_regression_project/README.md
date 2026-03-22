# California Housing Regression

This project trains a regression model to predict California housing values from tabular census-style features.

## Dataset

- Source: `sklearn.datasets.fetch_california_housing`
- Loaded directly in the script
- Adds one engineered categorical feature: `lat_bin`

## Pipeline

- Split the dataset into train and test sets
- Impute missing values
- One-hot encode categorical features
- Train a `HistGradientBoostingRegressor`
- Evaluate with MAE, RMSE, and R2

## Run

From the repository root:

```bash
python housing_regression_project/housing_regression_project.py
```

## Outputs

- `housing_regression_project/models/housing_regressor_YYYYMMDD_HHMMSS.joblib`
- `housing_regression_project/housing_regressor_latest.joblib`

## Notes

- The dataset may be downloaded and cached automatically the first time the script runs.
