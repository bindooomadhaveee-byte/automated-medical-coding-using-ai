"""Train the ICD-10 code classifier and save it to models/."""
import joblib
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "clinical_notes.csv"
MODEL = ROOT / "models" / "icd_model.joblib"


def main():
    if not DATA.exists():
        from src.generate_data import build
        build().to_csv(DATA, index=False)

    df = pd.read_csv(DATA)
    df["clean"] = df["note"].apply(clean_text)
    code_desc = df.drop_duplicates("icd10_code").set_index("icd10_code")["description"].to_dict()

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["icd10_code"], test_size=0.2, random_state=42, stratify=df["icd10_code"]
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=5.0)),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, preds):.3f}\n")
    print(classification_report(y_test, preds, zero_division=0))

    joblib.dump({"pipeline": pipe, "code_desc": code_desc}, MODEL)
    print(f"Model saved to {MODEL}")


if __name__ == "__main__":
    main()
