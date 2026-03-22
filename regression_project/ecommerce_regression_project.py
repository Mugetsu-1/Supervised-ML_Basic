from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


LEAKAGE_COLUMNS = ["Profit"]


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "commercesaledataCSV" / "ecommerce_sales_data (2).csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {data_path}")

    df = pd.read_csv(data_path)

    target_col = "Sales"
    y = df[target_col]
    X: pd.DataFrame = df.drop(columns=[target_col, *LEAKAGE_COLUMNS], errors="ignore")

    if "Order Date" in X.columns:
        order_date = pd.to_datetime(X["Order Date"], errors="coerce")
        X = X.drop(columns=["Order Date"])
        X["order_year"] = order_date.dt.year
        X["order_month"] = order_date.dt.month
        X["order_day"] = order_date.dt.day

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    base_model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    learning_rate=0.05,
                    max_depth=8,
                    max_iter=400,
                    random_state=42,
                ),
            ),
        ]
    )

    model = base_model
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("=== Regression Project (Ecommerce Sales) ===")
    print("Dataset source: local CSV file in commercesaledataCSV/")
    print("Excluded features: Profit (to avoid target leakage)")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples:  {len(X_test)}")
    print(f"MAE:           {mae:.4f}")
    print(f"RMSE:          {rmse:.4f}")
    print(f"R2 Score:      {r2:.4f}")

    base_dir = Path(__file__).resolve().parent
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    versioned_path = models_dir / f"regression_model_{version}.joblib"
    latest_path = base_dir / "regression_model_latest.joblib"

    joblib.dump(model, versioned_path)
    joblib.dump(model, latest_path)
    print(f"\nSaved versioned model to: {versioned_path}")
    print(f"Updated latest model at:  {latest_path}")


if __name__ == "__main__":
    main()
