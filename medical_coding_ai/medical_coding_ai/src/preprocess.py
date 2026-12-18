import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "with", "for", "is", "was",
    "has", "have", "had", "by", "at", "after", "no", "known", "advised", "given",
}


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers and remove common stopwords."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)
