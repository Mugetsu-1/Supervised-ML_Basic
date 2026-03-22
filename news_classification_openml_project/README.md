# OpenML Fake News Classification

This project trains a binary text classifier that labels news as `FAKE` or `REAL` using the OpenML `Fake-News` dataset.

## Dataset

- Source: OpenML dataset `Fake-News` version 1
- Loaded directly in the script
- Required columns: `title`, `text`, and `label`

## Pipeline

- Combine `title` and `text` into one input field
- Convert text into TF-IDF unigram and bigram features
- Train a `LogisticRegression` classifier
- Evaluate with accuracy, F1 score, classification report, and confusion matrix

## Run

From the repository root:

```bash
python news_classification_openml_project/news_classification_project.py
```

## Outputs

- `news_classification_openml_project/models/news_classifier_YYYYMMDD_HHMMSS.joblib`
- `news_classification_openml_project/news_classifier_latest.joblib`

## Notes

- Internet access is required the first time the dataset is fetched from OpenML.
