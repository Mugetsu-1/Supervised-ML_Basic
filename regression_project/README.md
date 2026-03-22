# Ecommerce Sales Regression

This project trains a tabular regression model to predict `Sales` from order context stored in a local ecommerce dataset.

## Dataset

- File: `../commercesaledataCSV/ecommerce_sales_data (2).csv`
- Target column: `Sales`
- Date features are extracted from `Order Date`

## Pipeline

- Split the data into train and test sets
- Impute missing numeric and categorical values
- One-hot encode categorical columns
- Train a `HistGradientBoostingRegressor`
- Evaluate with MAE, RMSE, and R2

## Run

From the repository root:

```bash
python regression_project/ecommerce_regression_project.py
```

## Outputs

- `regression_project/models/regression_model_YYYYMMDD_HHMMSS.joblib`
- `regression_project/regression_model_latest.joblib`

## Notes

- The script excludes `Profit` from the feature set to avoid target leakage when predicting `Sales`.
- This project depends on the local `commercesaledataCSV/` directory being present.
