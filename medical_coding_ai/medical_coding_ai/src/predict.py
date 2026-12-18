"""Inference helpers + command line interface."""
import argparse
import joblib
from pathlib import Path

from src.preprocess import clean_text

MODEL = Path(__file__).resolve().parent.parent / "models" / "icd_model.joblib"
_cache = {}


def _load():
    if "m" not in _cache:
        if not MODEL.exists():
            raise FileNotFoundError("Model not found. Run: python -m src.train")
        _cache["m"] = joblib.load(MODEL)
    return _cache["m"]


def predict_codes(note: str, top_k: int = 3):
    """Return the top-k suggested ICD-10 codes with confidence scores."""
    bundle = _load()
    pipe, desc = bundle["pipeline"], bundle["code_desc"]
    probs = pipe.predict_proba([clean_text(note)])[0]
    ranked = sorted(zip(pipe.classes_, probs), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {"code": c, "description": desc.get(c, ""), "confidence": round(float(p), 3)}
        for c, p in ranked
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Suggest ICD-10 codes for a clinical note")
    ap.add_argument("note", help="Clinical note text in quotes")
    ap.add_argument("-k", type=int, default=3, help="number of suggestions")
    args = ap.parse_args()
    for r in predict_codes(args.note, args.k):
        print(f"{r['code']:<9} {r['confidence']:<6} {r['description']}")
