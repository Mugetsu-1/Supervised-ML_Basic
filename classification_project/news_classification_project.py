from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_local_news_data(project_root: Path) -> pd.DataFrame:
    fake_path = project_root / "NewsCSV" / "fake.csv"
    true_path = project_root / "NewsCSV" / "true.csv"
    missing_files = [str(path) for path in (fake_path, true_path) if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            "Missing local dataset files. Expected: " + ", ".join(missing_files)
        )

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    fake_df["label"] = 0
    true_df["label"] = 1
    df = pd.concat([fake_df, true_df], ignore_index=True)
    return df.fillna("")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    df = load_local_news_data(project_root)
    df["combined_text"] = (
        df["title"].astype(str).str.strip() + " " + df["text"].astype(str).str.strip()
    )

    X = df["combined_text"]
    y = df["label"]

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
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("=== Classification Project (Fake News Detection) ===")
    print("Dataset source: local CSV files in NewsCSV/")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples:  {len(X_test)}")
    print(f"Accuracy:      {accuracy:.4f}")
    print(f"F1 Score:      {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["fake", "true"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    base_dir = Path(__file__).resolve().parent
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    versioned_path = models_dir / f"classification_model_{version}.joblib"
    latest_path = base_dir / "classification_model_latest.joblib"

    joblib.dump(model, versioned_path)
    joblib.dump(model, latest_path)
    print(f"\nSaved versioned model to: {versioned_path}")
    print(f"Updated latest model at:  {latest_path}")


if __name__ == "__main__":
    main()
