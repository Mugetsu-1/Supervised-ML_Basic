# Local Fake News Classification

This project trains a binary text classifier that labels news articles as fake or true using local CSV files stored in the repository.

## Dataset

- Files: `../NewsCSV/fake.csv` and `../NewsCSV/true.csv`
- Text fields used: `title` and `text`
- Labels are created in code from the source file each row came from

## Pipeline

- Combine `title` and `text` into one input field
- Convert text into TF-IDF unigram and bigram features
- Train a `LogisticRegression` classifier
- Evaluate with accuracy, F1 score, classification report, and confusion matrix

## Run

From the repository root:

```bash
python classification_project/news_classification_project.py
```

## Outputs

- `classification_project/models/classification_model_YYYYMMDD_HHMMSS.joblib`
- `classification_project/classification_model_latest.joblib`

## Notes

- This project depends on the local `NewsCSV/` directory being present.
- Training this local-data variant takes longer than the OpenML variant because it uses a larger CSV dataset stored in the repo.
