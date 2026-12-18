"""Generates a small synthetic training dataset of clinical notes -> ICD-10 codes.

NOTE: This is toy data for demonstration only. For a real project use
de-identified datasets such as MIMIC-III/IV (requires credentialed access).
"""
import random
import pandas as pd
from pathlib import Path

CODES = {
    "E11.9": ("Type 2 diabetes mellitus without complications", [
        "patient with type 2 diabetes mellitus, elevated blood glucose, on metformin",
        "long standing diabetes, high HbA1c, increased thirst and frequent urination",
        "type 2 diabetic, blood sugar uncontrolled, advised diet and insulin review",
    ]),
    "I10": ("Essential (primary) hypertension", [
        "patient has high blood pressure 160/100, on amlodipine, no chest pain",
        "essential hypertension, headache, elevated bp readings on repeated visits",
        "hypertensive patient, bp uncontrolled, advised salt restriction and medication",
    ]),
    "J45.909": ("Unspecified asthma, uncomplicated", [
        "wheezing and shortness of breath, history of asthma, inhaler use",
        "asthmatic patient with night cough and wheeze, salbutamol relief",
        "bronchial asthma, episodic breathlessness triggered by dust, uses inhaler",
    ]),
    "J18.9": ("Pneumonia, unspecified organism", [
        "fever, productive cough, chest x-ray shows lung consolidation, pneumonia",
        "high fever with chills and cough, crackles on auscultation, diagnosed pneumonia",
        "lung infection with infiltrates on x-ray, breathlessness, started antibiotics",
    ]),
    "K21.9": ("Gastro-esophageal reflux disease without esophagitis", [
        "burning chest pain after meals, acid regurgitation, gerd, given omeprazole",
        "heartburn and sour taste in mouth, worse when lying down, reflux disease",
        "acid reflux symptoms, epigastric burning, improves with proton pump inhibitor",
    ]),
    "M54.5": ("Low back pain", [
        "patient complains of lower back pain after lifting, no leg weakness",
        "chronic low back pain, stiffness in lumbar region, physiotherapy advised",
        "lumbago with muscle spasm, pain on bending, analgesics prescribed",
    ]),
    "N39.0": ("Urinary tract infection, site not specified", [
        "burning micturition, frequent urination, urine culture positive, uti",
        "painful urination with lower abdominal pain, urinary tract infection, antibiotics given",
        "dysuria and urgency, pus cells in urine, treated for urinary infection",
    ]),
    "I21.9": ("Acute myocardial infarction, unspecified", [
        "severe crushing chest pain radiating to left arm, ST elevation, troponin raised, heart attack",
        "acute myocardial infarction, sweating, chest pain, elevated cardiac enzymes",
        "sudden chest tightness with ECG changes and positive troponin, admitted to ICU",
    ]),
    "G43.909": ("Migraine, unspecified, not intractable", [
        "recurrent throbbing headache with nausea and photophobia, migraine",
        "one sided headache with aura, vomiting, sensitivity to light and sound",
        "migraine attack, pulsating headache, relieved by rest in dark room and triptan",
    ]),
    "A09": ("Infectious gastroenteritis and colitis, unspecified", [
        "loose stools, vomiting and abdominal cramps for two days, gastroenteritis",
        "acute diarrhea with dehydration, nausea, suspected infective gastroenteritis, ORS given",
        "watery diarrhoea and fever after street food, treated for stomach infection",
    ]),
}

PREFIXES = ["", "Chief complaint: ", "History: ", "Clinical note: ", "Assessment: "]
SUFFIXES = ["", " Follow up in one week.", " Advised rest and hydration.", " No known drug allergies."]


def build(n_per_template: int = 8, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    rows = []
    for code, (desc, templates) in CODES.items():
        for t in templates:
            for _ in range(n_per_template):
                text = random.choice(PREFIXES) + t + random.choice(SUFFIXES)
                rows.append({"note": text, "icd10_code": code, "description": desc})
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "clinical_notes.csv"
    df = build()
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
