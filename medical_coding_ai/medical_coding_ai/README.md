# Automated Medical Coding using AI

A simple base project that reads a free-text clinical note and suggests the most
likely **ICD-10** diagnosis codes using NLP (TF-IDF) and Machine Learning (Logistic Regression).

## Project structure
```
medical_coding_ai/
├── app.py                  # Flask web app + JSON API
├── requirements.txt
├── data/clinical_notes.csv # synthetic training data (generated)
├── models/                 # trained model is saved here
├── src/
│   ├── generate_data.py    # creates the toy dataset
│   ├── preprocess.py       # text cleaning
│   ├── train.py            # trains + evaluates the model
│   └── predict.py          # inference + CLI
├── templates/index.html    # web UI
└── tests/test_predict.py
```

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python -m src.generate_data     # 1. create dataset
python -m src.train             # 2. train model
python -m src.predict "burning urination and frequent urine, culture positive"   # 3. CLI
python app.py                   # 4. web app at http://127.0.0.1:5000
pytest                          # 5. tests (optional: pip install pytest)
```

API example:
```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
     -d '{"note": "chest pain radiating to left arm, troponin raised"}'
```

## How it works
1. **Preprocess** – lowercase, remove punctuation/stopwords.
2. **Vectorize** – TF-IDF with unigrams + bigrams.
3. **Classify** – Logistic Regression gives probabilities per ICD-10 code.
4. **Output** – top-k codes with description and confidence.

## Limitations
- Trained on small synthetic data covering only 10 codes; not for clinical use.
- Real systems need large de-identified datasets (e.g. MIMIC-IV), multi-label coding
  (a note can have many codes), and human coder review.

## Ideas for extension
- Multi-label classification (OneVsRest) for multiple codes per note
- Transformer models (BioBERT / ClinicalBERT) via Hugging Face
- Add CPT/procedure codes, negation detection (e.g. "no chest pain"), and explainability
