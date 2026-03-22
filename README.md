# Supervised Learning Lab

Recommended repository name: `supervised-learning-lab`

This repository is a small collection of supervised machine learning projects focused on text classification and tabular regression. Each project trains a model, evaluates it, and saves both a timestamped artifact and a `latest` model file.

## Project Overview

| Project | Task | Dataset Source | Model |
| --- | --- | --- | --- |
| [`classification_project/README.md`](classification_project/README.md) | Fake news classification from local CSV files | `NewsCSV/fake.csv` and `NewsCSV/true.csv` | TF-IDF + Logistic Regression |
| [`news_classification_openml_project/README.md`](news_classification_openml_project/README.md) | Fake news classification from OpenML | OpenML `Fake-News` v1 | TF-IDF + Logistic Regression |
| [`regression_project/README.md`](regression_project/README.md) | Ecommerce sales regression | `commercesaledataCSV/ecommerce_sales_data (2).csv` | HistGradientBoostingRegressor |
| [`housing_regression_project/README.md`](housing_regression_project/README.md) | California housing regression | `sklearn.datasets.fetch_california_housing` | HistGradientBoostingRegressor |

## Install

```bash
python -m pip install -r requirements.txt
```

Notes:
- `news_classification_openml_project/` needs internet access to download the OpenML dataset.
- `housing_regression_project/` may download the California housing dataset on first run if it is not already cached.
- The local-data projects expect the `NewsCSV/` and `commercesaledataCSV/` folders to remain in the repository.

## Run

From the repository root:

```bash
python classification_project/news_classification_project.py
python news_classification_openml_project/news_classification_project.py
python regression_project/ecommerce_regression_project.py
python housing_regression_project/housing_regression_project.py
```

## Outputs

Each project writes its trained model into its own folder:

- `classification_project/models/classification_model_YYYYMMDD_HHMMSS.joblib`
- `classification_project/classification_model_latest.joblib`
- `news_classification_openml_project/models/news_classifier_YYYYMMDD_HHMMSS.joblib`
- `news_classification_openml_project/news_classifier_latest.joblib`
- `regression_project/models/regression_model_YYYYMMDD_HHMMSS.joblib`
- `regression_project/regression_model_latest.joblib`
- `housing_regression_project/models/housing_regressor_YYYYMMDD_HHMMSS.joblib`
- `housing_regression_project/housing_regressor_latest.joblib`

## Repository Notes

- This repo is better described as a supervised-learning practice workspace than a single application.
- The ecommerce regression script intentionally excludes `Profit` from training features because it can leak post-sale information into the target prediction.
- Generated model artifacts and Python cache files are build outputs, not source code and should stay untracked.
