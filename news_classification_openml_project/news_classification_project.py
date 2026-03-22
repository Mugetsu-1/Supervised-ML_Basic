from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def main() -> None:
    data = fetch_openml(name="Fake-News", version=1, as_frame=True)
    df = data.frame.copy()

    required_cols = {"title", "text", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    df = df.fillna("")
    df["combined_text"] = df["title"].astype(str).str.strip() + " " + df["text"].astype(str).str.strip()

    X = df["combined_text"]
    y = df["label"].astype(str).str.upper()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    max_features=100000,
                    ngram_range=(1, 2),
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1500, random_state=42)),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label="REAL")

    print("=== Classification Project (Fake vs Real News) ===")
    print("Dataset source: OpenML - Fake-News (version 1)")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples:  {len(X_test)}")
    print(f"Accuracy:      {accuracy:.4f}")
    print(f"F1 Score:      {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=["FAKE", "REAL"]))
    print("Confusion Matrix [FAKE, REAL]:")
    print(confusion_matrix(y_test, y_pred, labels=["FAKE", "REAL"]))

    base_dir = Path(__file__).resolve().parent
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    versioned_path = models_dir / f"news_classifier_{version}.joblib"
    latest_path = base_dir / "news_classifier_latest.joblib"

    joblib.dump(model, versioned_path)
    joblib.dump(model, latest_path)
    print(f"\nSaved versioned model to: {versioned_path}")
    print(f"Updated latest model at:  {latest_path}")


if __name__ == "__main__":
    main()
